/**
 * Finding a Blender executable at run time and running a script in it.
 *
 * Nothing here names a particular machine. Blender is looked up, in order, in the plugin's
 * `blenderPath` setting, the `SPATIAL3D_BLENDER` environment variable, the `PATH`, the usual
 * install locations of each platform, and on Windows the file association and uninstall
 * records. The first candidate whose `--version` reports a supported release wins.
 * @module @shee94/dsh-spatial3d/blender
 */
import { spawn } from 'node:child_process'
import { existsSync, readdirSync, statSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

/** Oldest Blender whose Python API this plugin is written against. */
export const MIN_BLENDER = [4, 2, 0]

const IS_WINDOWS = process.platform === 'win32'
/** Interpreter checks already made, by executable. */
const checked = new Map()
/** Blender's own log fills stdout; keep only the tail for diagnostics. */
const LOG_TAIL_BYTES = 200 * 1024
const MAX_OUTPUT_BYTES = 32 * 1024 * 1024

function isFile(file) {
  try {
    return statSync(file).isFile()
  } catch {
    return false
  }
}

function joinIf(...parts) {
  const [head, ...rest] = parts
  return typeof head === 'string' && head !== '' ? path.join(head, ...rest) : undefined
}

/** Numbers in a directory name, newest first: Blender 5.4 before Blender 4.2 before Blender. */
function versionKey(name) {
  const numbers = (name.match(/\d+/g) ?? []).slice(0, 3).map(Number)
  return numbers.reduce((total, value, index) => total + value / 1000 ** index, 0)
}

/** Sub-directories of `root` whose name starts with "Blender", newest first. */
function blenderDirs(root) {
  if (!root) return []
  let entries
  try {
    entries = readdirSync(root, { withFileTypes: true })
  } catch {
    return []
  }
  return entries
    .filter((entry) => entry.isDirectory() && /^blender/i.test(entry.name))
    .sort((a, b) => versionKey(b.name) - versionKey(a.name) || a.name.localeCompare(b.name))
    .map((entry) => path.join(root, entry.name))
}

/** Blender executables on the `PATH`. */
export function pathCandidates() {
  // Only real executables: a .cmd or .bat shim cannot be started directly by Node.
  const names = IS_WINDOWS ? ['blender.exe'] : ['blender']
  const found = []
  for (const entry of (process.env.PATH ?? '').split(IS_WINDOWS ? ';' : ':')) {
    const dir = entry.trim().replace(/^"(.*)"$/, '$1')
    if (dir === '') continue
    for (const name of names) {
      const file = path.join(dir, name)
      if (isFile(file)) found.push(file)
    }
  }
  return found
}

function windowsCandidates() {
  const found = []
  const roots = [
    joinIf(process.env.ProgramFiles, 'Blender Foundation'),
    joinIf(process.env['ProgramFiles(x86)'], 'Blender Foundation'),
    joinIf(process.env.LOCALAPPDATA, 'Programs', 'Blender Foundation'),
    joinIf(process.env.ProgramW6432, 'Blender Foundation'),
  ]
  for (const root of roots) {
    for (const dir of blenderDirs(root)) found.push(path.join(dir, 'blender.exe'))
  }
  const fixed = [
    joinIf(process.env.ProgramData, 'chocolatey', 'bin', 'blender.exe'),
    joinIf(process.env.ProgramData, 'chocolatey', 'lib', 'blender', 'tools', 'blender.exe'),
    joinIf(os.homedir(), 'scoop', 'apps', 'blender', 'current', 'blender.exe'),
    joinIf(os.homedir(), 'scoop', 'shims', 'blender.exe'),
    joinIf(process.env['ProgramFiles(x86)'], 'Steam', 'steamapps', 'common', 'Blender', 'blender.exe'),
    joinIf(process.env.ProgramFiles, 'Steam', 'steamapps', 'common', 'Blender', 'blender.exe'),
  ]
  for (const file of fixed) if (file !== undefined && isFile(file)) found.push(file)
  return found
}

function macCandidates() {
  const found = []
  for (const dir of blenderDirs('/Applications')) found.push(path.join(dir, 'Contents', 'MacOS', 'Blender'))
  const home = joinIf(os.homedir(), 'Applications')
  for (const dir of blenderDirs(home)) found.push(path.join(dir, 'Contents', 'MacOS', 'Blender'))
  for (const file of ['/opt/homebrew/bin/blender', '/usr/local/bin/blender']) if (isFile(file)) found.push(file)
  return found
}

function linuxCandidates() {
  const found = []
  for (const root of ['/opt', os.homedir()]) {
    for (const dir of blenderDirs(root)) {
      const file = path.join(dir, 'blender')
      if (isFile(file)) found.push(file)
    }
  }
  for (const file of ['/usr/bin/blender', '/usr/local/bin/blender', '/snap/bin/blender']) if (isFile(file)) found.push(file)
  return found
}

/**
 * Places a Blender install is commonly found on this platform, in the order they are tried.
 * @returns {string[]} existing executables.
 */
export function standardCandidates() {
  const found = IS_WINDOWS ? windowsCandidates() : process.platform === 'darwin' ? macCandidates() : linuxCandidates()
  return found.filter((file) => isFile(file))
}

/** Run one process and collect its output, keeping only the tail when it is long. */
function spawnProcess(command, args, { signal, timeoutMs, cwd }) {
  return new Promise((resolve, reject) => {
    let child
    try {
      child = spawn(command, args, { cwd, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true })
    } catch (error) {
      // Newer Node versions throw here instead of emitting an 'error' event.
      reject(new Error(`cannot start "${command}": ${error.message}`))
      return
    }
    const out = []
    const err = []
    let size = 0
    let state = 'exit'
    const stop = (why) => {
      if (state !== 'exit') return
      state = why
      child.kill()
    }
    const timer = timeoutMs > 0 ? setTimeout(() => stop('timeout'), timeoutMs) : undefined
    const onAbort = () => stop('abort')
    signal?.addEventListener('abort', onAbort, { once: true })
    if (signal?.aborted) stop('abort')
    const done = (code) => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      resolve({ code, stdout: tail(Buffer.concat(out)), stderr: tail(Buffer.concat(err)), state })
    }
    const collect = (list) => (chunk) => {
      size += chunk.length
      if (size > MAX_OUTPUT_BYTES) stop('overflow')
      else list.push(chunk)
    }
    child.stdout.on('data', collect(out))
    child.stderr.on('data', collect(err))
    child.on('error', (error) => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      reject(new Error(`cannot start "${command}": ${error.message}`))
    })
    child.on('close', (code) => done(code))
  })
}

function tail(buffer) {
  const text = buffer.toString('utf8')
  return text.length <= LOG_TAIL_BYTES ? text : '...\n' + text.slice(-LOG_TAIL_BYTES)
}

/** Read "Blender 5.4.0 Alpha" as [5, 4, 0]. */
export function parseVersion(text) {
  const match = /Blender\s+(\d+)\.(\d+)(?:\.(\d+))?/i.exec(text)
  return match === null ? undefined : [Number(match[1]), Number(match[2]), Number(match[3] ?? 0)]
}

/** Whether `version` is `minimum` or newer, comparing major, minor and patch in order. */
export function versionAtLeast(version, minimum) {
  for (let i = 0; i < 3; i++) {
    if (version[i] !== minimum[i]) return version[i] > minimum[i]
  }
  return true
}

/** Ask an executable for its version and check that this plugin supports it. */
async function validate(blender, signal) {
  const cached = checked.get(blender)
  if (cached !== undefined) return cached
  let result
  try {
    result = await spawnProcess(blender, ['--version'], { signal, timeoutMs: 60_000 })
  } catch (error) {
    const failure = { ok: false, detail: `${blender}: ${error.message}` }
    checked.set(blender, failure)
    return failure
  }
  const version = parseVersion(`${result.stdout}\n${result.stderr}`)
  let entry
  if (version === undefined) {
    entry = { ok: false, detail: `${blender}: it did not report a Blender version` }
  } else if (!versionAtLeast(version, MIN_BLENDER)) {
    entry = { ok: false, detail: `${blender}: Blender ${version.join('.')} is older than ${MIN_BLENDER.join('.')}` }
  } else {
    entry = { ok: true, blender, version: version.join('.') }
  }
  checked.set(blender, entry)
  return entry
}

function regExe() {
  const system = joinIf(process.env.SystemRoot, 'System32', 'reg.exe')
  return system !== undefined && isFile(system) ? system : 'reg'
}

/** One `reg query`; the output text, or null when the key or tool is absent. */
async function regQuery(key, signal) {
  try {
    const result = await spawnProcess(regExe(), ['query', key], { signal, timeoutMs: 10_000 })
    return result.state === 'exit' && result.code === 0 ? result.stdout : null
  } catch {
    return null
  }
}

/** The string value of a `reg query` output block, whatever the console language calls the default value. */
function regString(output) {
  if (output === null) return undefined
  for (const line of output.split(/\r?\n/)) {
    const at = line.lastIndexOf('REG_SZ')
    if (at >= 0) return line.slice(at + 6).trim()
  }
  return undefined
}

/** The executable in a shell open command such as `"C:\Program Files\Blender Foundation\Blender 5.4\blender.exe" "%1"`. */
function commandExecutable(command) {
  if (command === undefined) return undefined
  const quoted = /^"([^"]+)"/.exec(command.trim())
  const file = quoted !== null ? quoted[1] : command.trim().split(/\s+/)[0]
  return /blender(\.exe)?$/i.test(file) ? file : undefined
}

/** Blender installs recorded by Windows: the .blend file association, then uninstall entries. */
async function registryCandidates(signal) {
  const found = []
  const open = commandExecutable(regString(await regQuery('HKCR\\.blend\\shell\\open\\command', signal)))
  if (open !== undefined && isFile(open)) found.push(open)
  const roots = [
    'HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall',
    'HKLM\\SOFTWARE\\WOW6432Node\\Microsoft\\Windows\\CurrentVersion\\Uninstall',
    'HKCU\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Uninstall',
  ]
  for (const root of roots) {
    const listing = await regQuery(root, signal)
    if (listing === null) continue
    const keys = listing.split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => /^HKEY_/i.test(line) && /\\blender[^\\]*$/i.test(line))
    for (const key of keys) {
      const location = regString(await regQuery(key, signal))
      if (location === undefined) continue
      const file = path.join(location.replace(/[\\/]+$/, ''), 'blender.exe')
      if (isFile(file) && !found.includes(file)) found.push(file)
    }
  }
  return found
}

/**
 * Return the first usable Blender: a setting or environment variable that names one, or
 * one that is installed where this platform keeps it.
 * @param {unknown} configured - the plugin's `blenderPath` setting, when set.
 * @param {AbortSignal} [signal] - cancels the lookup.
 * @returns {Promise<{blender: string, version: string}>} the executable and its version.
 */
export async function ensureBlender(configured, signal) {
  const named = [configured, process.env.SPATIAL3D_BLENDER]
    .filter((value) => typeof value === 'string' && value.trim() !== '')
    .map((value) => value.trim())
  for (const blender of named) {
    if (/[\\/]/.test(blender) && !existsSync(blender)) {
      throw new Error(`Blender was not found at "${blender}". Check the plugin's blenderPath setting or the SPATIAL3D_BLENDER environment variable.`)
    }
    const entry = await validate(blender, signal)
    if (entry.ok) return entry
    throw new Error(`${entry.detail}. Set the plugin's blenderPath setting or the SPATIAL3D_BLENDER environment variable to a Blender ${MIN_BLENDER.join('.')} or newer.`)
  }
  const tried = []
  const automatic = [...pathCandidates(), ...standardCandidates()]
  if (IS_WINDOWS) automatic.push(...await registryCandidates(signal))
  for (const blender of automatic) {
    const entry = await validate(blender, signal)
    if (entry.ok) return entry
    tried.push(entry.detail)
  }
  throw new Error(`Blender ${MIN_BLENDER.join('.')} or newer was not found (${automatic.length} place(s) checked)`
    + (tried.length > 0 ? `:\n${tried.join('\n')}` : '.')
    + '\nInstall Blender, or set the plugin\'s blenderPath setting or the SPATIAL3D_BLENDER environment variable to its executable.')
}

/**
 * Run one Python script in Blender, headless and with factory settings.
 * @param {string} blender - an executable that passed {@link ensureBlender}.
 * @param {string} script - absolute path of the Python script.
 * @param {string[]} args - arguments after the `--` separator.
 * @param {{signal?: AbortSignal, timeoutMs?: number, cwd?: string}} options - run options.
 * @returns {Promise<{code: number|null, stdout: string, stderr: string, state: 'exit'|'timeout'|'abort'|'overflow'}>} the run.
 */
export function runBlender(blender, script, args, { signal, timeoutMs, cwd } = {}) {
  return spawnProcess(blender, ['-b', '--factory-startup', '--python-exit-code', '2', '--python', script, '--', ...args], {
    signal, timeoutMs, cwd,
  })
}

/** Forget cached version checks; for tests that change the environment between runs. */
export function resetBlenderCache() {
  checked.clear()
}
