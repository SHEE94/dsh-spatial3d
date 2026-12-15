/**
 * Host half of `@shee94/dsh-spatial3d`: eight model-facing `spatial3d_*` tools on `ctx.tools` and the
 * embedded `spatial3d` skill on `ctx.skills`.
 * @module @shee94/dsh-spatial3d
 */
import { readFileSync } from 'node:fs'
import path from 'node:path'
import { BUNDLE_DIR } from './python.js'
import { registerTools } from './tools.js'

/** Cordis plugin name used by Loader diagnostics. */
export const name = 'spatial3d'

/**
 * Required services. Only `tools` is listed; `fs`, `workingDirectory`, `skills`, `attachments` and
 * `llm` are read when a call needs them, so a composition without one still loads the plugin.
 */
export const inject = ['tools']

const SKILL_DIR = path.join(BUNDLE_DIR, 'skills', 'spatial3d')

/**
 * Mount the plugin.
 * @param {import('@deepseek-ai/cordis').Context} ctx - the host plugin context.
 * @param {Record<string, unknown>} [config] - the entry's live configuration: `pythonPath`, `blenderPath`, `timeoutSeconds`, `blenderTimeoutSeconds`.
 */
export function apply(ctx, config) {
  const settings = config !== null && typeof config === 'object' ? config : {}
  // `ctx.tools.register` returns a disposer bound to this fiber, so disposing the entry unregisters the tools.
  registerTools(ctx, settings)
  ctx.inject(['skills'], (injected) => {
    const skills = injected.skills
    if (skills === undefined || typeof skills.register !== 'function') return undefined
    return injected.effect(() => {
      let loaded
      try {
        loaded = loadSkill()
      } catch (error) {
        ctx.logger?.warn(`spatial3d: could not read the bundled skill: ${error instanceof Error ? error.message : String(error)}`)
        return () => {}
      }
      return skills.register({
        name: 'spatial3d',
        description: loaded.description,
        ...loaded.whenToUse === undefined ? {} : { whenToUse: loaded.whenToUse },
        content: loaded.content,
        source: 'runtime',
        path: path.join(SKILL_DIR, 'SKILL.md'),
        provider: 'runtime',
        resourceBase: { kind: 'directory', path: SKILL_DIR },
      })
    }, 'spatial3d: spatial3d skill')
  })
}

/**
 * Read the bundled skill: its frontmatter description and the markdown body after it.
 * @returns {{description: string, whenToUse?: string, content: string}} the skill definition.
 */
function loadSkill() {
  const raw = readFileSync(path.join(SKILL_DIR, 'SKILL.md'), 'utf8')
  const match = /^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/.exec(raw)
  if (match === null) throw new Error('skills/spatial3d/SKILL.md has no frontmatter')
  const fields = {}
  for (const line of match[1].split(/\r?\n/)) {
    const field = /^([A-Za-z][A-Za-z0-9_-]*):\s*(.*)$/.exec(line)
    if (field !== null) fields[field[1]] = field[2].replace(/^["']|["']$/g, '').trim()
  }
  const description = fields.description
  if (typeof description !== 'string' || description === '') {
    throw new Error('skills/spatial3d/SKILL.md has no description in its frontmatter')
  }
  return {
    description,
    ...typeof fields.whenToUse === 'string' && fields.whenToUse !== '' ? { whenToUse: fields.whenToUse } : {},
    content: match[2].trim(),
  }
}
