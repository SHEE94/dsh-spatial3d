/**
 * The finished-picture pipeline: stage a scene with the Python engine, build and render it in
 * Blender, then grade the frames.
 * @module @shee94/dsh-spatial3d/finish
 */
import path from 'node:path'
import { ensureBlender, runBlender } from './blender.js'
import { BUNDLE_DIR } from './python.js'

/** The Blender-side script, shipped in the bundle. */
export const BLENDER_SCRIPT = path.join(BUNDLE_DIR, 'blender', 'finish.py')

/**
 * The result object a Blender run prints on its last `RESULT ` line.
 * @param {string} stdout - everything Blender printed.
 * @returns {Record<string, unknown> | undefined} the parsed object, if there is one.
 */
export function parseBlenderResult(stdout) {
  const line = stdout.split(/\r?\n/).filter(text => text.startsWith('RESULT ')).pop()
  if (line === undefined) return undefined
  try {
    const value = JSON.parse(line.slice('RESULT '.length))
    return value !== null && typeof value === 'object' && !Array.isArray(value) ? value : undefined
  } catch {
    return undefined
  }
}

function blenderFailure(run, version) {
  const lines = `${run.stderr}\n${run.stdout}`.split(/\r?\n/).map(text => text.trim()).filter(text => text !== '')
  const reported = lines.filter(text => text.startsWith('ERROR:')).pop()
  const tail = lines.slice(-8).join('\n')
  const detail = reported ?? tail
  return `Blender ${version} could not finish the scene${detail === '' ? ` (exit code ${run.code})` : `:\n${detail}`}`
}

/**
 * Stage a scene, render it in Blender and grade the result.
 * @param {object} options - the job.
 * @param {(args: string[]) => Promise<Record<string, any>>} options.engine - runs one engine command.
 * @param {AbortSignal} [options.signal] - cancels the run.
 * @param {unknown} [options.blenderPath] - the plugin's `blenderPath` setting.
 * @param {number} [options.blenderTimeoutMs] - time allowed for Blender.
 * @param {string} [options.source] - model file to finish; omit when `script` is given.
 * @param {string} [options.script] - build script to run.
 * @param {string} [options.out] - with `script`: where the plain model is saved as well.
 * @param {string} options.workDir - directory for the brief, textures and .blend.
 * @param {string} options.sheet - where the sheet of diagnostic views is saved.
 * @param {string} options.beauty - where the finished picture is saved.
 * @param {string} [options.glb] - where the finished model is exported.
 * @param {string} [options.blend] - where the Blender scene is saved.
 * @param {object} [options.params] - tool arguments: style, whitebox, frames, materials, views, mode, resolution, focus, markIssues, up, ground, tolerance.
 * @param {object} [options.size] - picture size: `width`, `height`, `samples`.
 * @returns {Promise<{staged: Record<string, any>, finished: boolean, blender?: Record<string, any>, blenderError?: string, frames: Array<{frame: number, path: string}>, beauty?: string, glb?: string, blend?: string}>} the outcome.
 */
export async function finishScene(options) {
  const { engine, signal, blenderPath, blenderTimeoutMs = 600_000, source, script, out, workDir, sheet, beauty, glb, blend } = options
  const params = options.params ?? {}
  const size = options.size ?? {}
  const stage = ['stage']
  if (script !== undefined) {
    stage.push('--script', script)
    if (out !== undefined) stage.push('--out', out)
  } else {
    stage.push(source)
  }
  stage.push('--out-dir', workDir, '--image', sheet, '--style', params.style ?? 'auto')
  if (params.whitebox === true || params.style === 'clay') stage.push('--whitebox')
  if (params.markIssues === true) stage.push('--mark-issues')
  if (Array.isArray(params.frames) && params.frames.length > 0) stage.push('--frames', params.frames.join(','))
  for (const override of params.materials ?? []) stage.push('--override', JSON.stringify(override))
  if (params.views?.length) stage.push('--views', ...params.views)
  stage.push('--mode', params.mode ?? 'shaded', '--resolution', String(params.resolution ?? 448))
  if (typeof params.focus === 'string') stage.push('--focus', params.focus)
  stage.push('--up', params.up ?? 'auto', '--ground', params.ground ?? 'auto')
  if (typeof params.tolerance === 'number') stage.push('--tolerance', String(params.tolerance))
  if (typeof size.width === 'number') stage.push('--width', String(size.width))
  if (typeof size.height === 'number') stage.push('--height', String(size.height))
  if (typeof size.samples === 'number') stage.push('--samples', String(size.samples))
  if (glb !== undefined) stage.push('--export-glb', glb)
  if (blend !== undefined) stage.push('--export-blend', blend)
  const staged = await engine(stage)

  let found
  try {
    found = await ensureBlender(blenderPath, signal)
  } catch (error) {
    const blenderError = error instanceof Error ? error.message : String(error)
    // No Blender: still deliver. A Python-rendered preview picture and a single-file
    // three.js viewer for the GLB; animation and the full look keep waiting for Blender.
    const model = typeof glb === 'string' ? glb : (typeof source === 'string' ? source : '')
    let fallback
    try {
      if (model !== '' && typeof beauty === 'string') {
        const viewer = beauty.replace(/\.png$/i, '.viewer.html')
        fallback = await engine(['fallback', model, '--out', beauty, '--html', viewer, '--resolution', '900'])
      }
    } catch {
      fallback = undefined
    }
    return { staged, finished: false, blenderError, frames: [], ...(fallback ? { fallback } : {}) }
  }
  const run = await runBlender(found.blender, BLENDER_SCRIPT, [staged.briefPath], { signal, timeoutMs: blenderTimeoutMs, cwd: workDir })
  if (run.state === 'timeout') throw new Error(`Blender ${found.version} did not finish within ${Math.round(blenderTimeoutMs / 1000)} s`)
  if (run.state === 'abort') throw new Error('the call was cancelled')
  const info = parseBlenderResult(run.stdout)
  if (run.code !== 0 || info === undefined || !Array.isArray(info.frames) || info.frames.length === 0) {
    throw new Error(blenderFailure(run, found.version))
  }
  const raw = info.frames.map(frame => frame.path)
  const grade = raw.length === 1
    ? ['grade', raw[0], '--out', beauty, '--style', staged.style]
    : ['grade', '--frames', raw.join(','), '--labels', info.frames.map(frame => `frame ${frame.frame}`).join(','),
      '--out', beauty, '--style', staged.style]
  await engine(grade)
  return {
    staged, finished: true, frames: info.frames, beauty,
    glb: typeof info.glb === 'string' ? info.glb : undefined,
    blend: typeof info.blend === 'string' ? info.blend : undefined,
    blender: { version: info.blender ?? found.version, engine: info.engine, device: info.device, seconds: info.seconds },
  }
}
