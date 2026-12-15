/**
 * The model-facing tools: brief, inspect, render, build, finish, repair and assess 3D models.
 *
 * Geometry is read, written and checked by the Python engine. Finished pictures (materials,
 * textures, lights, backdrop, skeleton, animation) are made by Blender and graded by the engine.
 * @module @shee94/dsh-spatial3d/tools
 */
import { existsSync } from 'node:fs'
import { mkdir, readFile, readdir, rm, stat, unlink, writeFile } from 'node:fs/promises'
import { execFile } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { ensureBlender, runBlender } from './blender.js'
import { finishScene, parseBlenderResult } from './finish.js'
import { BUNDLE_DIR, ENGINE_DIR, ensurePython, runEngine } from './python.js'

const VIEWS = ['front', 'back', 'right', 'left', 'top', 'bottom', 'persp_front', 'persp_back']
const MODES = ['shaded', 'height', 'normal', 'wire']
const OPERATIONS = ['weld', 'clean', 'fill_holes', 'fix_normals', 'snap_grid', 'drop_to_ground', 'align',
  'snap_rotation', 'transform', 'merge', 'snap', 'separate']
const FORMATS = ['.obj', '.stl', '.ply', '.off', '.gltf', '.glb']
const STYLES = ['auto', 'studio', 'interior', 'architectural', 'nature', 'landscape', 'character', 'vehicle', 'stylized', 'night', 'space', 'game', 'clay']
// Kept in step with spatial3d.materials.KINDS.
const MATERIAL_KINDS = ['plastic', 'matte', 'metal', 'brushed_metal', 'chrome', 'gold', 'wood', 'stone', 'concrete',
  'marble', 'brick', 'paving', 'ceramic', 'glass', 'fabric', 'leather', 'rubber', 'carpaint', 'grass', 'ground',
  'water', 'foliage', 'skin', 'emission', 'paper', 'clay']
const DEFAULT_VIEWS = ['front', 'right', 'top', 'persp_front']
const DEFAULT_RESOLUTION = 448
const TEXT_LIMIT = 24_000
const IMAGE_DIR = path.join(os.tmpdir(), 'dsh-spatial3d')
/** The Blender-side repair script, shipped in the bundle. */
const REPAIR_SCRIPT = path.join(BUNDLE_DIR, 'blender', 'repair.py')
const QUALITY = {
  draft: { width: 640, height: 360, samples: 48 },
  standard: { width: 1280, height: 720 },
}

const PATH = { type: 'string', required: true, description: 'Path of the model file: OBJ, STL, PLY, OFF, glTF or GLB.' }
const UP = {
  type: 'string', enum: ['auto', 'y', 'z'],
  description: "Up axis of the file; 'auto' (default) reads glTF as Y-up and shows every model Z-up.",
}
const GROUND = {
  type: 'string',
  description: "Ground height: 'auto' (default) is z = 0, 'lowest' is the lowest point of the model, or a number in scene units.",
}
const TOLERANCE = {
  type: 'number',
  description: 'Distance below which two points count as the same; default is derived from the model size.',
}
const OBJECTS = { type: 'array', items: { type: 'string' }, description: 'Object names to act on; default is every object.' }
const VIEWS_PARAM = {
  type: 'array', items: { type: 'string', enum: VIEWS },
  description: 'Views to draw side by side; default is front, right, top and persp_front.',
}
const MODE = {
  type: 'string', enum: MODES,
  description: "Rendering mode of the view sheet: 'shaded' (default) shows colours and light, 'height' colours by height, "
    + "'normal' shows surface orientation, 'wire' shows the mesh.",
}
const RESOLUTION = { type: 'integer', description: 'Pixels per view in the sheet, from 128 to 1024; default 448.' }
const OUT = {
  type: 'string', required: true,
  description: 'Path of the model file to write, inside the session working directory. The format follows the extension: '
    + '.glb, .gltf, .obj, .stl, .ply or .off.',
}
const STYLE = {
  type: 'string', enum: STYLES,
  description: "Look of the finished picture: 'auto' (default) picks one from what the scene is (furniture, building, "
    + 'landscape, character, vehicle, toy, night, space, game, clear-day landscape). The other names set it by hand. '
    + "'clay' is a plain white model: use it only when a white model is asked for.",
}
const WHITEBOX = {
  type: 'boolean',
  description: 'Render a plain white model instead of a finished picture. Use it only when a white model is asked for.',
}
const QUALITY_PARAM = {
  type: 'string', enum: ['draft', 'standard'],
  description: "Size of the finished picture: 'standard' (default) is 1280x720; 'draft' is 640x360 and much faster.",
}
const MARK_ISSUES = { type: 'boolean', description: 'Draw markers where issues were found on the view sheet; default false.' }

const RIGGED = 'repairing a rigged file is not supported: the skeleton would be lost. '
  + 'Rebuild the model from its script (spatial3d_build) instead.'

/** What a glTF file carries besides geometry: the engine's own gltf_features, which no command prints. */
const ENGINE_FEATURES = 'import json, sys\nfrom spatial3d import io\nprint(json.dumps(io.gltf_features(sys.argv[1])))\n'

const execFileAsync = promisify(execFile)

/** Run a short engine snippet in the plugin's Python and return what it printed. */
async function engineCode(python, code, values, { signal, timeoutMs, cwd }) {
  const env = { ...process.env }
  for (const key of Object.keys(env)) {
    if (/^PYTHON(PATH|IOENCODING|UTF8|DONTWRITEBYTECODE)$/i.test(key)) delete env[key]
  }
  Object.assign(env, { PYTHONPATH: ENGINE_DIR, PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' })
  let stdout
  try {
    ({ stdout } = await execFileAsync(python, ['-c', code, ...values], {
      cwd, env, signal, timeout: timeoutMs, maxBuffer: 4 * 1024 * 1024, encoding: 'utf8', windowsHide: true,
    }))
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('the call was cancelled')
    if (error.killed) throw new Error(`the spatial3d engine did not finish within ${Math.round(timeoutMs / 1000)} s`)
    throw new Error(String(error.stderr ?? '').trim().replace(/^ERROR:\s*/, '') || `the spatial3d engine exited with code ${error.code}`)
  }
  return JSON.parse(stdout.trim())
}

function isGltf(file) {
  return ['.glb', '.gltf'].includes(path.extname(file).toLowerCase())
}

const REPORT = {
  text: { type: 'string', required: true },
  errors: { type: 'integer', required: true },
  warnings: { type: 'integer', required: true },
  info: { type: 'integer', required: true },
}
const PICTURES = {
  type: 'array', required: true,
  description: 'The pictures made: the finished picture first, then the sheet of views. Each one is attached for the model to see when it accepts images.',
  items: {
    type: 'object', additionalProperties: false,
    properties: {
      role: { type: 'string', required: true, description: "What the picture is: 'beauty' or 'views'." },
      path: { type: 'string', required: true, description: 'Absolute path of the PNG.' },
      attachmentId: { type: 'string' },
      mediaType: { type: 'string', enum: ['image/png', 'image/jpeg', 'image/webp'] },
      bytes: { type: 'integer' },
      width: { type: 'integer' },
      height: { type: 'integer' },
      unavailable: { type: 'string', description: 'Why the picture was not attached, when it was not.' },
    },
  },
}
const LOOK = {
  style: { type: 'string', required: true, description: 'Name of the look that was used.' },
  whitebox: { type: 'boolean', required: true, description: 'Whether the picture is a plain white model.' },
  finished: { type: 'boolean', required: true, description: 'Whether Blender made the finished picture.' },
  blender: { type: 'string', description: 'Blender version, render engine and device that made the picture.' },
  blenderError: { type: 'string', description: 'Why no finished picture was made, when none was.' },
}

function clip(text) {
  const value = String(text ?? '')
  return value.length <= TEXT_LIMIT ? value : `${value.slice(0, TEXT_LIMIT)}\n...[truncated ${value.length - TEXT_LIMIT} characters]`
}

function renderText(value) {
  return [{ type: 'text', text: value.text }]
}

/** Text plus the machine-readable lines an agent can copy straight into a build script. */
function renderBrief(value) {
  const lines = [value.text]
  if (value.script) lines.push('', 'STARTER SCRIPT (copy this as is; it already builds a detailed model):', value.script)
  return [{ type: 'text', text: lines.join('\n') }]
}

function renderPictures(value) {
  const blocks = renderText(value)
  for (const picture of value.pictures ?? []) {
    if (typeof picture.attachmentId !== 'string') continue
    blocks.push({
      type: 'image',
      attachment: {
        attachmentId: picture.attachmentId, mediaType: picture.mediaType, bytes: picture.bytes,
        width: picture.width, height: picture.height,
      },
    })
  }
  return blocks
}

function push(args, flag, value) {
  if (value !== undefined && value !== null) args.push(flag, String(value))
}

async function sessionCwd(ctx, exec) {
  const directories = ctx.get('workingDirectory')
  if (directories === undefined) throw new Error('the working directory service is not mounted')
  if (exec.agent === undefined) return directories.defaultDirectory
  return directories.ensure(exec.agent, exec.signal)
}

/** Resolve an existing model file through the filesystem backend and return its local path. */
async function resolveInput(ctx, exec, requested, cwd) {
  const fs = ctx.get('fs')
  if (fs === undefined) throw new Error('the filesystem service is not mounted')
  const target = await fs.resolve(requested, { cwd, signal: exec.signal })
  const info = await fs.stat(target, exec.signal)
  if (info === undefined) throw new Error(`cannot read "${requested}": file not found`)
  if (info.type !== 'file') throw new Error(`cannot read "${requested}": not a regular file`)
  const host = fs.processPath(target)
  if (!existsSync(host)) throw new Error(`cannot read "${requested}": the file is not on the local host`)
  return host
}

/**
 * Resolve a file to write and make sure its directory exists. The engine writes the file
 * directly, so it must lie inside the session working directory.
 */
async function resolveOutput(ctx, exec, requested, cwd) {
  const fs = ctx.get('fs')
  if (fs === undefined) throw new Error('the filesystem service is not mounted')
  let host
  try {
    host = fs.processPath(await fs.resolve(requested, { cwd, signal: exec.signal }))
  } catch (error) {
    if (!path.isAbsolute(requested)) throw new Error(`cannot resolve "${requested}": ${error.message}`)
    host = requested
  }
  const relative = path.relative(cwd, host)
  if (relative === '' || relative.startsWith('..') || path.isAbsolute(relative)) {
    throw new Error(`"${requested}" is outside the session working directory (${cwd}); write the file inside it`)
  }
  if (!FORMATS.includes(path.extname(host).toLowerCase())) {
    throw new Error(`cannot save "${requested}": the format follows the extension; use one of ${FORMATS.join(', ')}`)
  }
  await mkdir(path.dirname(host), { recursive: true })
  return host
}

/** Remove preview pictures and work folders older than a day; failures never affect a call. */
async function pruneOld() {
  try {
    const cutoff = Date.now() - 24 * 60 * 60 * 1000
    for (const name of await readdir(IMAGE_DIR)) {
      const entry = path.join(IMAGE_DIR, name)
      const info = await stat(entry)
      if (info.mtimeMs >= cutoff) continue
      if (info.isDirectory()) await rm(entry, { recursive: true, force: true })
      else await unlink(entry)
    }
  } catch {
    // A missing directory or a locked file is not a reason to fail a render.
  }
}

function safeStem(modelPath) {
  return path.basename(modelPath, path.extname(modelPath)).replace(/[^\w.-]+/g, '_') || 'model'
}

/** A fresh name under the preview folder; the folder is pruned once a day. */
async function tempName(modelPath, suffix) {
  await mkdir(IMAGE_DIR, { recursive: true })
  await pruneOld()
  return path.join(IMAGE_DIR, `${safeStem(modelPath)}-${process.pid.toString(36)}-${Date.now().toString(36)}${suffix}`)
}

/** Whether the calling model route accepts image input; unknown means no. */
async function modelAcceptsImages(ctx, exec) {
  const agent = exec.agent
  const llm = ctx.get('llm')
  if (agent === undefined || llm === undefined) return false
  const header = agent.session.requestHeader()?.config
  const model = header?.model ?? agent.options?.model
  const provider = header?.provider ?? agent.options?.provider
  if (typeof provider !== 'string' || typeof model !== 'string') return false
  try {
    const { inputModalities = [] } = await llm.resolveModelInfo(provider, model, exec.signal)
    return inputModalities.includes('image')
  } catch {
    return false
  }
}

/**
 * Store a rendered PNG as an attachment for the model to see.
 * @returns {Promise<{ref?: {attachmentId: string, mediaType: string, bytes: number, width: number, height: number}, reason?: string}>}
 */
async function attachImage(ctx, exec, file, name) {
  const attachments = ctx.get('attachments')
  if (attachments === undefined) return { reason: 'no attachment service is mounted' }
  if (!(await modelAcceptsImages(ctx, exec))) return { reason: 'the current model does not accept images' }
  const data = await readFile(file)
  const limits = attachments.imageLimits
  if (data.byteLength > limits.maxImageBytes) {
    return { reason: `the image is ${data.byteLength} bytes, over the ${limits.maxImageBytes}-byte limit; use quality "draft"` }
  }
  const [ref] = await attachments.saveImages([{ data, mediaType: 'image/png', name }])
  if (ref === undefined || ref.mediaType === 'image/gif') return { reason: 'the attachment service did not store the image' }
  return { ref }
}

/** Add the pictures to a result and say in the text whether the model can see them. */
async function withPictures(ctx, exec, result, pictures) {
  const value = { ...result, text: clip(result.text), pictures: [] }
  for (const { role, file, name } of pictures) {
    const attached = await attachImage(ctx, exec, file, name)
    const entry = { role, path: file }
    if (attached.ref !== undefined) {
      const { attachmentId, mediaType, bytes, width, height } = attached.ref
      Object.assign(entry, { attachmentId, mediaType, bytes, width, height })
    } else {
      entry.unavailable = attached.reason
      value.text += `\nNo image was attached for the ${role} picture: ${attached.reason}. The PNG is at ${file}.`
    }
    value.pictures.push(entry)
  }
  return value
}

function blenderLine(blender) {
  return `${blender.version}, ${blender.engine} on ${blender.device}, ${blender.seconds} s`
}

function lookFields(outcome) {
  const staged = outcome.staged
  return {
    style: staged.style, whitebox: staged.whitebox, finished: outcome.finished,
    ...outcome.finished ? { blender: blenderLine(outcome.blender) } : { blenderError: outcome.blenderError },
    ...outcome.fallback?.viewer ? { viewer: outcome.fallback.viewer } : {},
    ...outcome.fallback ? { fallback: 'python' } : {},
  }
}

function finishNote(outcome) {
  const staged = outcome.staged
  const facts = `Result: finished ${outcome.finished ? 'yes' : 'no'}; style ${staged.style}; `
    + `whitebox ${staged.whitebox ? 'yes' : 'no'}; errors ${staged.errors}; warnings ${staged.warnings}; info ${staged.info}.`
  if (!outcome.finished) {
    if (outcome.fallback?.text) {
      return `\n${facts}\nNo finished picture was made: ${outcome.blenderError}\n`
        + 'Blender is not available, so the fallback took over:\n' + outcome.fallback.text
        + '\nA simple model or a web page can go ahead with these. Animation and a fully lit, textured beauty shot still need Blender.'
    }
    return `\n${facts}\nNo finished picture was made: ${outcome.blenderError}\n`
      + 'Only the plain sheet of views was made; it is a diagnostic render, not the finished look. '
      + 'Set up Blender as the message says, then call the tool again.'
  }
  return `\n${facts}\nFinished picture: ${outcome.beauty} (Blender ${blenderLine(outcome.blender)}).`
}

/**
 * Register every tool on the calling context.
 * @param {import('@deepseek-ai/cordis').Context} ctx - the plugin context; must carry `tools`.
 * @param {Record<string, unknown>} config - the entry's live configuration: `pythonPath`, `blenderPath`, `timeoutSeconds`, `blenderTimeoutSeconds`.
 * @returns {Array<() => void>} disposers, one per registered tool.
 */
export function registerTools(ctx, config) {
  const seconds = Number(config.timeoutSeconds)
  const timeoutMs = (Number.isFinite(seconds) && seconds > 0 ? seconds : 900) * 1000
  const blenderSeconds = Number(config.blenderTimeoutSeconds)
  const blenderTimeoutMs = (Number.isFinite(blenderSeconds) && blenderSeconds > 0 ? blenderSeconds : 600) * 1000

  async function engine(exec, args, cwd) {
    const { python } = await ensurePython(config.pythonPath, exec.signal)
    return runEngine(python, args, { signal: exec.signal, timeoutMs, cwd })
  }

  /** The repair as it has always been: the engine reads, repairs and writes the file. */
  async function engineRepair(exec, args, host, out, cwd) {
    const cli = common(args, ['repair', host, out, '--ops', args.operations.join(',')])
    if (args.objects?.length) cli.push('--objects', ...args.objects)
    push(cli, '--eps', args.eps)
    push(cli, '--grid', args.grid)
    push(cli, '--axis', args.axis)
    push(cli, '--mode', args.mode)
    if (args.translate?.length === 3) cli.push('--translate', ...args.translate.map(String))
    push(cli, '--rotate-axis', args.rotateAxis)
    push(cli, '--rotate-degrees', args.rotateDegrees)
    if (args.scale?.length === 3) cli.push('--scale', ...args.scale.map(String))
    push(cli, '--max-perimeter', args.maxPerimeter)
    push(cli, '--target', args.target)
    return engine(exec, cli, cwd)
  }

  /**
   * The repair for a file with its own look: Blender repairs the meshes and writes the file with
   * its materials, textures, UVs, lights and cameras. The engine's own repair code decides every
   * step and writes the log, and its inspection before and after comes back with the result.
   */
  async function blenderRepair(exec, args, host, out, cwd) {
    const found = await ensureBlender(config.blenderPath, exec.signal)
    const spec = await tempName(host, '.repair.json')
    let repaired
    try {
      await writeFile(spec, JSON.stringify({
        path: host, out, operations: args.operations, objects: args.objects ?? [], eps: args.eps ?? null,
        grid: args.grid ?? null, axis: args.axis ?? 'z', mode: args.mode ?? null, translate: args.translate ?? null,
        rotate: args.rotateAxis === undefined ? null : { axis: args.rotateAxis, degrees: args.rotateDegrees },
        scale: args.scale ?? null, maxPerimeter: args.maxPerimeter ?? null, target: args.target ?? null,
        ground: args.ground ?? 'auto', tolerance: args.tolerance ?? null, up: args.up ?? 'auto',
      }), 'utf8')
      const run = await runBlender(found.blender, REPAIR_SCRIPT, [spec], { signal: exec.signal, timeoutMs: blenderTimeoutMs, cwd: path.dirname(out) })
      if (run.state === 'timeout') throw new Error(`Blender ${found.version} did not finish within ${Math.round(blenderTimeoutMs / 1000)} s`)
      if (run.state === 'abort') throw new Error('the call was cancelled')
      repaired = parseBlenderResult(run.stdout)
      const report = repaired?.report
      if (run.code !== 0 || repaired === undefined || !Array.isArray(repaired.log) || report?.after?.text === undefined) {
        const lines = `${run.stderr}\n${run.stdout}`.split(/\r?\n/).map(text => text.trim()).filter(text => text !== '')
        const reported = lines.filter(text => text.startsWith('ERROR:')).pop()
        throw new Error(`Blender ${found.version} could not repair the model`
          + (reported === undefined ? ` (exit code ${run.code})` : `: ${reported.slice('ERROR:'.length).trim()}`))
      }
    } finally {
      await unlink(spec).catch(() => {})
    }
    const { before, after } = repaired.report
    const text = `Before: ${before.errors} error(s), ${before.warnings} warning(s).\n`
      + repaired.log.join('\n')
      + `\nAfter: ${after.errors} error(s), ${after.warnings} warning(s).\n`
      + after.text
    return {
      text, log: repaired.log, format: repaired.format,
      errors: after.errors, warnings: after.warnings, info: after.info,
    }
  }

  /**
   * Repair a model. A glTF file that carries images, skins or animation is repaired in Blender so
   * that it keeps them; everything else takes the engine path, as before.
   */
  async function repairModel(exec, args, host, out, cwd) {
    if (!isGltf(host)) return engineRepair(exec, args, host, out, cwd)
    const { python } = await ensurePython(config.pythonPath, exec.signal)
    let features
    try {
      features = await engineCode(python, ENGINE_FEATURES, [host], { signal: exec.signal, timeoutMs, cwd })
    } catch {
      // Not a file the engine can describe: let the engine's own repair say what is wrong with it.
      return engineRepair(exec, args, host, out, cwd)
    }
    if (features.skins > 0) throw new Error(RIGGED)
    const carries = (features.images ?? 0) > 0 || (features.animations ?? 0) > 0 || (features.normals ?? 0) > 0
      || (features.uvs ?? 0) > 0
    if (!carries) return engineRepair(exec, args, host, out, cwd)
    if (!isGltf(out)) {
      const result = await engineRepair(exec, args, host, out, cwd)
      const carried = [features.images > 0 ? `${features.images} image(s)` : '', features.animations > 0 ? `${features.animations} animation(s)` : '']
        .filter(Boolean).join(' and ')
      return { ...result, text: `${result.text}\nNOTE the model carries ${carried}, which only a .glb or .gltf file can keep; `
        + `"${args.out}" was written without them.` }
    }
    return blenderRepair(exec, args, host, out, cwd)
  }

  function common(args, into) {
    into.push('--up', args.up ?? 'auto', '--ground', args.ground ?? 'auto')
    push(into, '--tolerance', args.tolerance)
    return into
  }

  function pictureArgs(args) {
    const resolution = Math.min(1024, Math.max(128, Math.round(args.resolution ?? DEFAULT_RESOLUTION)))
    return { style: args.style, whitebox: args.whitebox, frames: args.frames, materials: args.materials,
      views: args.views, mode: args.mode, resolution, focus: args.focus, markIssues: args.markIssues,
      up: args.up, ground: args.ground, tolerance: args.tolerance }
  }

  const inspect = defineTool({
    name: 'spatial3d_inspect',
    description: 'Inspect a 3D model file and report what is wrong with it: holes, open edges and unwelded seams, '
      + 'objects floating above the ground or resting on others, interpenetration, skewed or off-grid parts, '
      + 'mismatched sizes. Returns a text report with one line per object and a list of issues with locations.',
    parameters: {
      path: PATH,
      up: UP,
      ground: GROUND,
      tolerance: TOLERANCE,
      objects: { ...OBJECTS, description: 'Object names to report on; default is every object.' },
      grid: { type: 'number', description: 'Grid step to check alignment against; omit to infer it from the model.' },
      gap: {
        type: 'number',
        description: 'Report parts that are close but not joined when their gap is at most this distance. '
          + 'Default is 1% of the model diagonal; 0 turns the gap check off.',
      },
      aesthetics: {
        type: 'boolean',
        description: 'Also append proportion, palette, edge and silhouette measurements with rule-based flags.',
      },
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          ...REPORT,
          ground: { type: 'number', required: true, description: 'Ground height the report used.' },
          tolerance: { type: 'number', required: true, description: 'Distance below which two points counted as the same.' },
          aestheticFlags: { type: 'array', items: { type: 'string' } },
        },
      },
      render: (_args, value) => renderText(value),
    },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const cli = common(args, ['inspect', host])
      push(cli, '--gap', args.gap)
      if (args.objects?.length) cli.push('--objects', ...args.objects)
      push(cli, '--grid', args.grid)
      if (args.aesthetics) cli.push('--aesthetics')
      const result = await engine(exec, cli, cwd)
      return {
        text: clip(result.text), errors: result.errors, warnings: result.warnings, info: result.info,
        ground: result.ground, tolerance: result.tolerance,
        ...result.aestheticFlags === undefined ? {} : { aestheticFlags: result.aestheticFlags },
      }
    },
  })

  const brief = defineTool({
    name: 'spatial3d_brief',
    description: 'Turn what the user asked for, in their own words, into a modelling brief: what the subject is, '
      + 'the look (style), the palette with colours, the materials, the lighting, the camera, the parts the model '
      + 'must have, and the quality bar every model has to meet. Use it first when a request is vague or the user '
      + 'does not know the 3D words: it reads "a nicer little cabin" as a cabin with log walls, a stone base, a porch, '
      + 'glowing windows, pines around it and a three-quarter view, and it returns a starter script that already '
      + 'builds a detailed model with the palette, the lights and the camera in it. It also returns a glossary of the '
      + '3D terms it used, so the answer can explain them.',
    parameters: {
      request: {
        type: 'string', required: true,
        description: 'What the user asked for, in their own words; Chinese or English both work.',
      },
      style: {
        type: 'string', enum: STYLES,
        description: 'Force a look instead of choosing one from the request.',
      },
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          text: { type: 'string', required: true, description: 'The brief in words.' },
          style: { type: 'string', required: true },
          subject: { type: 'string', required: true },
          palette: { type: 'array', items: { type: 'string' } },
          materials: { type: 'array', items: { type: 'string' } },
          lights: { type: 'array', items: { type: 'string' } },
          camera: {
            type: 'object', required: true, additionalProperties: false,
            properties: {
              azimuth: { type: 'number', required: true },
              elevation: { type: 'number', required: true },
              fov: { type: 'number', required: true },
              margin: { type: 'number', required: true },
              blur: { type: 'number', required: true },
              target: { type: 'array', items: { type: 'number' }, description: 'The point the camera looks at, in model space.' },
            },
          },
          parts: { type: 'array', items: { type: 'string' } },
          notes: { type: 'array', items: { type: 'string' } },
          checklist: { type: 'array', items: { type: 'string' } },
          glossary: { type: 'array', items: { type: 'string' } },
          suggestions: { type: 'array', items: { type: 'string' } },
          script: { type: 'string', required: true, description: 'A starter script that already carries the look.' },
        },
      },
      render: (_args, value) => renderBrief(value),
    },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const cli = ['brief', args.request]
      push(cli, '--style', args.style)
      const result = await engine(exec, cli, cwd)
      return {
        text: clip(result.text), style: result.style, subject: result.subject,
        palette: result.palette, materials: result.materials, lights: result.lights,
        camera: result.camera, parts: result.parts, notes: result.notes,
        checklist: result.checklist, glossary: result.glossary, suggestions: result.suggestions,
        script: result.script,
      }
    },
  })

  const distances = defineTool({
    name: 'spatial3d_distances',
    description: 'Measure the surface-to-surface distance between the parts of a model and detect collisions: for every '
      + 'pair it says whether the two are in contact - TOUCHING (in contact, exactly right: no gap, no overlap), '
      + 'PENETRATING (in contact but clipping, with the depth and how much is inside) or GAP (not in contact, with '
      + 'the distance and the vector that closes it). Parts are connected islands, so two pieces that belong to one '
      + 'mesh are compared as well. Name objects to run a contact check on them: every pair among the named objects '
      + 'is listed whatever the distance. Use it to find out whether pieces are really joined and to see what a snap '
      + 'or separate operation would move.',
    parameters: {
      path: PATH,
      up: UP,
      tolerance: TOLERANCE,
      ground: GROUND,
      within: { type: 'number', description: 'List gaps up to this distance; default is 5% of the model diagonal.' },
      objects: { ...OBJECTS, description: 'Contact check of these objects: only their parts are compared, and every pair '
        + 'among them is listed whatever the distance. Default: all parts, with contacts and gaps within the limit.' },
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          text: { type: 'string', required: true },
          tolerance: { type: 'number', required: true },
          within: { type: 'number', required: true },
          touching: { type: 'integer', required: true },
          gaps: { type: 'integer', required: true },
          overlaps: { type: 'integer', required: true },
          collisions: { type: 'integer', required: true },
          parts: { type: 'integer', required: true },
        },
      },
      render: (_args, value) => renderText(value),
    },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const cli = common(args, ['distances', host])
      push(cli, '--within', args.within)
      if (args.objects?.length) cli.push('--objects', ...args.objects)
      const result = await engine(exec, cli, cwd)
      return {
        text: clip(result.text), tolerance: result.tolerance, within: result.within, touching: result.touching,
        gaps: result.gaps, overlaps: result.overlaps, collisions: result.collisions, parts: result.parts,
      }
    },
  })

  const render = defineTool({
    name: 'spatial3d_render',
    description: 'Render a 3D model as a finished picture: materials and textures, lighting, a backdrop and a look '
      + 'chosen from what the scene is (furniture, building, landscape, character, vehicle, toy, night). '
      + 'Also returns a sheet of plain views side by side with the issues marked, and an inspection report. '
      + 'A white model is made only when style "clay" or whitebox is asked for.',
    parameters: {
      path: PATH,
      style: STYLE,
      whitebox: WHITEBOX,
      quality: QUALITY_PARAM,
      views: VIEWS_PARAM,
      mode: MODE,
      resolution: RESOLUTION,
      focus: { type: 'string', description: 'Name of an object to zoom the view sheet onto; default shows the whole model.' },
      markIssues: MARK_ISSUES,
      up: UP,
      ground: GROUND,
      tolerance: TOLERANCE,
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          ...REPORT,
          views: { type: 'array', required: true, items: { type: 'string' } },
          ...LOOK,
          pictures: PICTURES,
        },
      },
      render: (_args, value) => renderPictures(value),
    },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const stem = safeStem(host)
      const workDir = await tempName(host, '')
      const sheet = path.join(workDir, 'views.png')
      const beauty = path.join(workDir, 'beauty.png')
      const outcome = await finishScene({
        engine: cli => engine(exec, cli, cwd), signal: exec.signal, blenderPath: config.blenderPath,
        blenderTimeoutMs, source: host, workDir, sheet, beauty, params: pictureArgs(args), size: QUALITY[args.quality] ?? QUALITY.standard,
      })
      const result = {
        text: outcome.staged.text + finishNote(outcome),
        views: outcome.staged.views ?? [], errors: outcome.staged.errors, warnings: outcome.staged.warnings,
        info: outcome.staged.info, ...lookFields(outcome),
      }
      const pictures = [{ role: 'views', file: sheet, name: `${stem}-views.png` }]
      if (outcome.finished) pictures.unshift({ role: 'beauty', file: beauty, name: `${stem}.png` })
      else if (outcome.fallback?.image) pictures.unshift({ role: 'beauty', file: beauty, name: `${stem}-python.png` })
      return withPictures(ctx, exec, result, pictures)
    },
  })

  const build = defineTool({
    name: 'spatial3d_build',
    description: 'Build a 3D model by running a Python modelling script, then finish it: materials and textures, lighting, '
      + 'a backdrop, a look chosen from what the scene is, skeleton and animation when the script declares them. '
      + 'Saves the finished model and returns an inspection report, aesthetic measurements, the finished picture and a '
      + 'sheet of plain views. The script must start with `from spatial3d import kit as k` and leave the finished model '
      + 'in a variable named `scene`.',
    parameters: {
      script: {
        type: 'string',
        description: 'The Python source of the modelling script, as text - not a path to a file. '
          + 'It is saved next to the model as a .py file. Give either script or scriptPath, not both.',
      },
      scriptPath: { type: 'string', description: 'Path of an existing modelling script to run instead of script.' },
      out: OUT,
      style: STYLE,
      whitebox: WHITEBOX,
      quality: QUALITY_PARAM,
      views: VIEWS_PARAM,
      mode: MODE,
      resolution: RESOLUTION,
      ground: GROUND,
      tolerance: TOLERANCE,
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          ...REPORT,
          path: { type: 'string', required: true, description: 'Absolute path of the saved model.' },
          scriptPath: { type: 'string', required: true },
          format: { type: 'string', required: true },
          scriptOutput: { type: 'string', required: true },
          aestheticFlags: { type: 'array', required: true, items: { type: 'string' } },
          views: { type: 'array', required: true, items: { type: 'string' } },
          ...LOOK,
          pictures: PICTURES,
        },
      },
      render: (_args, value) => renderPictures(value),
    },
    isConcurrencySafe: () => false,
    async execute(args, exec) {
      if ((args.script === undefined) === (args.scriptPath === undefined)) {
        throw new Error('give either script (Python source) or scriptPath (an existing file), not both')
      }
      const cwd = await sessionCwd(ctx, exec)
      const out = await resolveOutput(ctx, exec, args.out, cwd)
      let scriptFile
      if (args.script !== undefined) {
        // A path here means the caller meant scriptPath: say so, instead of writing the
        // path into the file and failing with a confusing name error.
        const source = String(args.script)
        if (!source.includes('\n') && /^\s*[\w./\\ -]+\.py\s*$/.test(source)) {
          throw new Error(`script takes the Python source, not a file path. `
            + `Use scriptPath: '${source}' to run that file.`)
        }
        scriptFile = path.join(path.dirname(out), `${path.basename(out, path.extname(out))}.py`)
        await writeFile(scriptFile, args.script, 'utf8')
      } else {
        scriptFile = await resolveInput(ctx, exec, args.scriptPath, cwd)
      }
      const stem = safeStem(out)
      const workDir = path.join(path.dirname(out), `${stem}.finish`)
      const sheet = path.join(workDir, 'views.png')
      const beauty = path.join(workDir, 'beauty.png')
      const outcome = await finishScene({
        engine: cli => engine(exec, cli, cwd), signal: exec.signal, blenderPath: config.blenderPath,
        blenderTimeoutMs, script: scriptFile, out, workDir, sheet, beauty, glb: out,
        blend: path.join(workDir, 'scene.blend'), params: { ...pictureArgs(args), markIssues: true },
        size: QUALITY[args.quality] ?? QUALITY.standard,
      })
      const staged = outcome.staged
      const printed = String(staged.scriptOutput ?? '').trim()
      const result = {
        text: `Saved ${out} (${outcome.finished ? 'finished model with materials, textures and lights' : 'plain geometry'}).\n`
          + staged.text + finishNote(outcome) + (printed === '' ? '' : `\nScript output:\n${printed}`),
        errors: staged.errors, warnings: staged.warnings, info: staged.info, path: out, scriptPath: scriptFile,
        format: path.extname(out).slice(1).toLowerCase(), scriptOutput: staged.scriptOutput ?? '',
        aestheticFlags: staged.aestheticFlags ?? [], views: staged.views ?? [], ...lookFields(outcome),
      }
      const pictures = [{ role: 'views', file: sheet, name: `${stem}-views.png` }]
      if (outcome.finished) pictures.unshift({ role: 'beauty', file: beauty, name: `${stem}.png` })
      else if (outcome.fallback?.image) pictures.unshift({ role: 'beauty', file: beauty, name: `${stem}-python.png` })
      return withPictures(ctx, exec, result, pictures)
    },
  })

  const finish = defineTool({
    name: 'spatial3d_finish',
    description: 'Finish an existing 3D model file: give every part a material and texture, light it, place it on a '
      + 'backdrop in a look chosen from what the scene is, and save the finished model as GLB next to the Blender scene. '
      + 'A file that already carries skeletons, animation or images keeps them. Returns the finished picture, a sheet '
      + 'of plain views with the issues marked, and an inspection report. A white model is made only when style "clay" '
      + 'or whitebox is asked for.',
    parameters: {
      path: PATH,
      out: {
        type: 'string',
        description: 'Path of the finished GLB to write, inside the session working directory; '
          + 'default is the model name with ".finished.glb" next to the model.',
      },
      style: STYLE,
      whitebox: WHITEBOX,
      quality: QUALITY_PARAM,
      materials: {
        type: 'array',
        description: 'Material overrides. Each entry names an object or a material (or neither, for every object) and '
          + 'sets kind, color and any of roughness, metallic, scale, bump, coat, sheen, transmission, emission, texture.',
        items: {
          type: 'object', additionalProperties: false,
          properties: {
            object: { type: 'string', description: 'Object the override applies to.' },
            material: { type: 'string', description: 'Material name the override applies to.' },
            name: { type: 'string', description: 'Name of the material to create.' },
            kind: { type: 'string', enum: MATERIAL_KINDS },
            color: { type: 'string', description: 'Colour as #rrggbb.' },
            roughness: { type: 'number' },
            metallic: { type: 'number' },
            scale: { type: 'number', description: 'Texture repeats per scene unit.' },
            bump: { type: 'number' },
            coat: { type: 'number' },
            sheen: { type: 'number' },
            transmission: { type: 'number' },
            emission: { type: 'number' },
            texture: { type: 'string', description: 'Path of an image to use as the colour texture.' },
          },
        },
      },
      frames: { type: 'array', items: { type: 'integer' }, description: 'Frames of an animated file to render side by side; default is four spread over the animation.' },
      up: UP,
      ground: GROUND,
      tolerance: TOLERANCE,
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          ...REPORT,
          path: { type: 'string', required: true, description: 'Absolute path of the finished GLB.' },
          blend: { type: 'string', description: 'Absolute path of the Blender scene.' },
          views: { type: 'array', required: true, items: { type: 'string' } },
          ...LOOK,
          pictures: PICTURES,
        },
      },
      render: (_args, value) => renderPictures(value),
    },
    isConcurrencySafe: () => false,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const requested = args.out ?? path.join(path.dirname(host), `${safeStem(host)}.finished.glb`)
      const out = await resolveOutput(ctx, exec, requested, cwd)
      const stem = safeStem(out)
      const workDir = path.join(path.dirname(out), `${stem}.finish`)
      const sheet = path.join(workDir, 'views.png')
      const beauty = path.join(workDir, 'beauty.png')
      const blend = path.join(workDir, 'scene.blend')
      const outcome = await finishScene({
        engine: cli => engine(exec, cli, cwd), signal: exec.signal, blenderPath: config.blenderPath,
        blenderTimeoutMs, source: host, workDir, sheet, beauty, glb: out, blend,
        params: { ...pictureArgs(args), markIssues: true }, size: QUALITY[args.quality] ?? QUALITY.standard,
      })
      if (!outcome.finished && !outcome.fallback?.image) {
        throw new Error(`the model could not be finished: ${outcome.blenderError}\n`
          + 'spatial3d_finish needs Blender. Set the plugin\'s blenderPath setting or the SPATIAL3D_BLENDER environment variable.')
      }
      const staged = outcome.staged
      const result = {
        text: (outcome.finished
          ? `Saved ${out} (finished model) and ${blend} (Blender scene).\n` + staged.text
          : `Saved ${out} (plain geometry; Blender was not available).\n` + staged.text) + finishNote(outcome),
        errors: staged.errors, warnings: staged.warnings, info: staged.info, path: out, blend, views: staged.views ?? [],
        ...lookFields(outcome),
      }
      return withPictures(ctx, exec, result, [
        { role: 'beauty', file: beauty, name: `${stem}.png` },
        { role: 'views', file: sheet, name: `${stem}-views.png` },
      ])
    },
  })

  const repair = defineTool({
    name: 'spatial3d_repair',
    description: 'Repair a 3D model and save the result: weld seams, remove degenerate faces, fill holes, fix normals, '
      + 'snap to a grid, drop floating objects onto what is below them, align or straighten objects, move, rotate, '
      + 'scale, merge. Snap an object onto a target with snap (nearest surface, on top, or centred), and pull objects '
      + 'out of each other with separate; snap and separate with no objects named fix every loose or overlapping '
      + 'object automatically. A glTF file that carries textures or animation keeps them; a rigged file cannot be '
      + 'repaired. Returns what changed and the inspection report after the repair.',
    parameters: {
      path: PATH,
      out: { ...OUT, description: OUT.description + ' Use the same path as `path` to overwrite the model.' },
      operations: {
        type: 'array', required: true, items: { type: 'string', enum: OPERATIONS },
        description: 'Operations to apply, in order.',
      },
      objects: { ...OBJECTS, description: 'Object names to repair; default is every object.' },
      up: UP,
      ground: GROUND,
      tolerance: TOLERANCE,
      eps: { type: 'number', description: 'weld: vertices closer than this are merged; default is the tolerance.' },
      grid: { type: 'number', description: 'snap_grid: grid step to move vertices onto; required by snap_grid.' },
      axis: { type: 'string', enum: ['x', 'y', 'z'], description: 'align: axis along which to align; default z.' },
      mode: {
        type: 'string',
        description: "drop_to_ground: 'support' (default) lands on the object below, 'ground' falls to the ground plane. "
          + "align: 'center' (default), 'min' or 'max'. "
          + "snap: 'nearest' (default) closes the gap to the closest point of the target (or lifts out of an overlap), "
          + "'on' puts the object's lowest point on the target's top, 'center' centres it on the target in x and y.",
      },
      target: {
        type: 'string',
        description: 'snap: name of the object to snap to; default is what the object floats above, passes into, or is nearest to.',
      },
      translate: { type: 'array', items: { type: 'number' }, description: 'transform: offset [x, y, z].' },
      rotateAxis: { type: 'string', enum: ['x', 'y', 'z'], description: 'transform: axis to rotate about; needs rotateDegrees.' },
      rotateDegrees: { type: 'number', description: 'transform: rotation angle in degrees; needs rotateAxis.' },
      scale: { type: 'array', items: { type: 'number' }, description: 'transform: scale factors [x, y, z].' },
      maxPerimeter: { type: 'number', description: 'fill_holes: skip boundary loops longer than this.' },
    },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          ...REPORT,
          path: { type: 'string', required: true, description: 'Absolute path of the saved model.' },
          log: { type: 'array', required: true, items: { type: 'string' }, description: 'What each operation changed.' },
          format: { type: 'string', required: true },
        },
      },
      render: (_args, value) => renderText(value),
    },
    isConcurrencySafe: () => false,
    async execute(args, exec) {
      if ((args.rotateAxis === undefined) !== (args.rotateDegrees === undefined)) {
        throw new Error('transform: give rotateAxis and rotateDegrees together')
      }
      for (const name of ['translate', 'scale']) {
        if (args[name] !== undefined && args[name].length !== 3) throw new Error(`transform: ${name} needs exactly three numbers [x, y, z]`)
      }
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const out = await resolveOutput(ctx, exec, args.out, cwd)
      const result = await repairModel(exec, args, host, out, cwd)
      return {
        text: clip(`Saved ${out} (${result.format}).\n${result.text}`),
        path: out, log: result.log, format: result.format,
        errors: result.errors, warnings: result.warnings, info: result.info,
      }
    },
  })

  const aesthetics = defineTool({
    name: 'spatial3d_aesthetics',
    description: 'Measure how a 3D model reads visually: proportions, palette and contrast, edge treatment, '
      + 'silhouette complexity, composition. Returns measurements and rule-based flags with suggestions. '
      + 'These are heuristics, not a judgement of beauty.',
    parameters: { path: PATH, up: UP, ground: GROUND, tolerance: TOLERANCE },
    output: {
      schema: {
        type: 'object', additionalProperties: false,
        properties: {
          text: { type: 'string', required: true },
          flags: { type: 'array', required: true, items: { type: 'string' } },
        },
      },
      render: (_args, value) => renderText(value),
    },
    isConcurrencySafe: () => true,
    async execute(args, exec) {
      const cwd = await sessionCwd(ctx, exec)
      const host = await resolveInput(ctx, exec, args.path, cwd)
      const result = await engine(exec, common(args, ['aesthetics', host]), cwd)
      return { text: clip(result.text), flags: result.flags }
    },
  })

  return [brief, inspect, distances, render, build, finish, repair, aesthetics].map(tool => ctx.tools.register(tool))
}
