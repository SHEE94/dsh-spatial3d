/**
 * Finding a Python interpreter that has numpy and Pillow, and running the spatial3d engine in it.
 * @module @shee94/dsh-spatial3d/python
 */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))

/** The bundle directory and the Python package inside it. */
export const BUNDLE_DIR = path.resolve(HERE, '..')
export const ENGINE_DIR = path.join(BUNDLE_DIR, 'engine')

/** A run that prints more than this is stopped; reports are far smaller. */
const MAX_OUTPUT_BYTES = 16 * 1024 * 1024
/** Interpreter checks already made, by interpreter. */
const checked = new Map()

function dshHome() {
  return process.env.DSH_HOME || path.join(os.homedir(), '.dsh')
}

/**
 * Interpreters to try, in order: the row's `pythonPath`, `SPATIAL3D_PYTHON`, the DSH primary
 * runtime, then the interpreter on the PATH.
 * @param {unknown} configured - the row's `pythonPath`, when set.
 * @returns {string[]} candidate interpreters.
 */
export function pythonCandidates(configured) {
  const list = []
  if (typeof configured === 'string' && configured.trim() !== '') list.push(configured.trim())
  if (process.env.SPATIAL3D_PYTHON) list.push(process.env.SPATIAL3D_PYTHON)
  const runtime = path.join(dshHome(), 'dsh-runtimes', 'dsh-primary-runtime', 'dependencies', 'python')
  list.push(process.platform === 'win32' ? path.join(runtime, 'python.exe') : path.join(runtime, 'bin', 'python3'))
  list.push(process.platform === 'win32' ? 'python' : 'python3')
  return list
}

/**
 * Run one interpreter and collect its output.
 * @param {string} python - interpreter.
 * @param {string[]} args - arguments.
 * @param {{cwd?: string, env?: NodeJS.ProcessEnv, signal?: AbortSignal, timeoutMs?: number}} options - run options.
 * @returns {Promise<{code: number|null, stdout: string, stderr: string, state: 'exit'|'timeout'|'abort'|'overflow'}>} the run.
 */
function spawnPython(python, args, { cwd, env, signal, timeoutMs }) {
  return new Promise((resolve, reject) => {
    let child
    try {
      child = spawn(python, args, { cwd, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true })
    } catch (error) {
      // Newer Node versions throw here instead of emitting an 'error' event.
      reject(new Error(`cannot start "${python}": ${error.message}`))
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
      resolve({ code, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8'), state })
    }
    child.stdout.on('data', (chunk) => {
      size += chunk.length
      if (size > MAX_OUTPUT_BYTES) stop('overflow')
      else out.push(chunk)
    })
    child.stderr.on('data', (chunk) => {
      size += chunk.length
      if (size <= MAX_OUTPUT_BYTES) err.push(chunk)
    })
    child.on('error', (error) => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
      reject(new Error(`cannot start "${python}": ${error.message}`))
    })
    child.on('close', (code) => done(code))
  })
}

/**
 * Return the first candidate interpreter that can import numpy and Pillow.
 * @param {unknown} configured - the row's `pythonPath`, when set.
 * @param {AbortSignal} [signal] - cancels the check.
 * @returns {Promise<{python: string, versions: string}>} the interpreter and its library versions.
 */
export async function ensurePython(configured, signal) {
  const tried = []
  for (const python of pythonCandidates(configured)) {
    if (/[\\/]/.test(python) && !existsSync(python)) {
      tried.push(`${python}: not found`)
      continue
    }
    const cached = checked.get(python)
    if (cached !== undefined) {
      if (cached.ok) return cached
      tried.push(cached.detail)
      continue
    }
    let result
    try {
      result = await spawnPython(python, ['-c', 'import numpy, PIL; print(numpy.__version__ + " " + PIL.__version__)'], {
        env: process.env, signal, timeoutMs: 30_000,
      })
    } catch (error) {
      const detail = `${python}: ${error.message}`
      checked.set(python, { ok: false, detail })
      tried.push(detail)
      continue
    }
    if (result.state === 'exit' && result.code === 0) {
      const entry = { ok: true, python, versions: result.stdout.trim() }
      checked.set(python, entry)
      return entry
    }
    const reason = result.state !== 'exit' ? result.state
      : result.stderr.trim().split('\n').filter(line => line.trim() !== '').pop() ?? `exit code ${result.code}`
    const detail = `${python}: ${reason}`
    checked.set(python, { ok: false, detail })
    tried.push(detail)
  }
  throw new Error('no Python interpreter with numpy and Pillow was found. Tried:\n' + tried.join('\n')
    + '\nSet pythonPath in the plugin configuration or the SPATIAL3D_PYTHON environment variable.')
}

/**
 * Run one engine command and return its JSON result.
 * @param {string} python - interpreter that passed {@link ensurePython}.
 * @param {string[]} args - arguments after `python -m spatial3d.cli`.
 * @param {{signal?: AbortSignal, timeoutMs?: number, cwd?: string}} options - run options.
 * @returns {Promise<Record<string, unknown>>} the parsed result object.
 */
export async function runEngine(python, args, { signal, timeoutMs, cwd }) {
  const env = { ...process.env }
  for (const key of Object.keys(env)) {
    if (/^PYTHON(PATH|IOENCODING|UTF8|DONTWRITEBYTECODE)$/i.test(key)) delete env[key]
  }
  env.PYTHONPATH = ENGINE_DIR
  env.PYTHONIOENCODING = 'utf-8'
  env.PYTHONUTF8 = '1'
  env.PYTHONDONTWRITEBYTECODE = '1'
  const result = await spawnPython(python, ['-m', 'spatial3d.cli', ...args], { cwd, env, signal, timeoutMs })
  if (result.state === 'timeout') throw new Error(`the spatial3d engine did not finish within ${Math.round(timeoutMs / 1000)} s`)
  if (result.state === 'abort') throw new Error('the call was cancelled')
  if (result.state === 'overflow') throw new Error('the spatial3d engine printed more than 16 MB')
  if (result.code !== 0) {
    throw new Error(result.stderr.trim().replace(/^ERROR:\s*/, '') || `the spatial3d engine exited with code ${result.code}`)
  }
  const text = result.stdout.trim()
  try {
    return JSON.parse(text)
  } catch {
    // Fall through to the last line that looks like a result object.
  }
  const last = text.split('\n').filter(line => line.startsWith('{')).pop()
  if (last !== undefined) {
    try {
      return JSON.parse(last)
    } catch {
      // Fall through to the failure below.
    }
  }
  throw new Error(`the spatial3d engine printed no result: ${text.slice(0, 300)}`)
}
