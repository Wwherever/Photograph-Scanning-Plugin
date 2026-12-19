import { spawn } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const PLUGIN_DIR = dirname(fileURLToPath(import.meta.url))
const SCAN_SCRIPT = join(PLUGIN_DIR, 'scan.py')

const TOOL_DESCRIPTION = [
  '把纸张/文档照片处理成白底黑字的扫描件：清理纸张阴影和底色、增强文字对比，',
  '同时保留证件照、彩色印章、徽标等显著彩色区域的颜色。',
  '支持单张图片或整个文件夹；文件夹会按文件名中的数字顺序批量处理。不会覆盖原图，默认也不会覆盖已存在的输出文件。',
].join('')

const PARAMETERS = {
  type: 'object',
  additionalProperties: false,
  properties: {
    input: {
      type: 'string',
      description:
        '要扫描的图片文件或文件夹。相对路径按当前会话工作目录解析。文件夹会处理其中的 JPG/PNG/WEBP/BMP/TIFF 图片，并按文件名中的数字顺序排列。',
    },
    output: {
      type: 'string',
      description:
        '输出位置，可省略。可以是文件夹；单张图片也可以给出以支持的图片扩展名结尾的输出文件名。省略时，文件夹输出到同级的“<文件夹名>扫描件”，单张图片输出到原目录并在文件名后加“扫描”。不能覆盖原图。',
    },
    max_edge: {
      type: 'integer',
      description: '输出长边的目标像素数，默认 2480。只放大不缩小，最多放大 3 倍；设为 0 保持原尺寸。',
    },
    quality: {
      type: 'integer',
      description: 'JPEG/WebP 输出质量，1-100，默认 90。',
    },
    keep_color: {
      type: 'boolean',
      description: '是否保留证件照、彩色印章、徽标等显著彩色区域的颜色，默认 true；设为 false 会整页转为黑白。',
    },
    format: {
      type: 'string',
      enum: ['same', 'jpeg', 'png', 'webp'],
      description: '输出格式，默认 same（保持原格式）；jpeg 输出 .jpg，png 输出 .png，webp 输出 .webp。',
    },
    overwrite: {
      type: 'boolean',
      description: '是否覆盖已经存在的输出文件，默认 false；默认遇到同名输出会报错，不会覆盖。输入图片本身永远不会被覆盖。',
    },
  },
  required: ['input'],
}

const OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['ok', 'kind', 'output', 'count', 'files', 'errors'],
  properties: {
    ok: { type: 'boolean' },
    kind: { type: 'string', enum: ['file', 'folder'] },
    output: { type: 'string' },
    count: { type: 'integer' },
    files: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['input', 'output', 'width', 'height', 'colorRegions'],
        properties: {
          input: { type: 'string' },
          output: { type: 'string' },
          width: { type: 'integer' },
          height: { type: 'integer' },
          colorRegions: { type: 'integer' },
        },
      },
    },
    errors: {
      type: 'array',
      items: {
        type: 'object',
        additionalProperties: false,
        required: ['input', 'message'],
        properties: {
          input: { type: 'string' },
          message: { type: 'string' },
        },
      },
    },
  },
}

function fail(message) {
  throw new Error(message)
}

function validateArguments(raw) {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    fail('参数必须是一个对象。')
  }
  const known = new Set(['input', 'output', 'max_edge', 'quality', 'keep_color', 'format', 'overwrite'])
  for (const key of Object.keys(raw)) {
    if (!known.has(key)) fail(`未知参数：${key}`)
  }
  const input = raw.input
  if (typeof input !== 'string' || input.trim() === '') fail('input 必须是非空的图片或文件夹路径。')
  let output
  if (raw.output !== undefined) {
    if (typeof raw.output !== 'string') fail('output 必须是路径字符串。')
    if (raw.output.trim() !== '') output = raw.output
  }
  const maxEdge = raw.max_edge === undefined ? 2480 : raw.max_edge
  if (!Number.isInteger(maxEdge) || maxEdge < 0 || maxEdge > 20000) {
    fail('max_edge 必须是 0 到 20000 之间的整数。')
  }
  const quality = raw.quality === undefined ? 90 : raw.quality
  if (!Number.isInteger(quality) || quality < 1 || quality > 100) {
    fail('quality 必须是 1 到 100 之间的整数。')
  }
  const keepColor = raw.keep_color === undefined ? true : raw.keep_color
  if (typeof keepColor !== 'boolean') fail('keep_color 必须是布尔值。')
  const format = raw.format === undefined ? 'same' : raw.format
  if (typeof format !== 'string' || !['same', 'jpeg', 'png', 'webp'].includes(format.toLowerCase())) {
    fail('format 只能是 same、jpeg、png 或 webp。')
  }
  const overwrite = raw.overwrite === undefined ? false : raw.overwrite
  if (typeof overwrite !== 'boolean') fail('overwrite 必须是布尔值。')
  return {
    input,
    output,
    maxEdge,
    quality,
    keepColor,
    format: format.toLowerCase(),
    overwrite,
  }
}

function expandHome(value) {
  if (value === '~') return homedir()
  if (value.startsWith('~/') || value.startsWith('~\\')) return join(homedir(), value.slice(2))
  return value
}

function resolveUserPath(value, cwd) {
  const expanded = expandHome(value)
  return isAbsolute(expanded) ? resolve(expanded) : resolve(cwd, expanded)
}

function currentDirectory(ctx, exec) {
  try {
    const service = ctx.get('workingDirectory')
    if (service !== undefined && exec.agent !== undefined) {
      const cwd = service.get(exec.agent.session)
      if (typeof cwd === 'string' && cwd !== '') return cwd
    }
  } catch {
    // A working-directory service is optional; process.cwd() is a usable fallback.
  }
  return process.cwd()
}

function dedicatedRuntimes() {
  const homes = [process.env.DSH_HOME, join(homedir(), '.dsh')].filter(
    (value) => typeof value === 'string' && value !== '',
  )
  const seen = new Set()
  const candidates = []
  for (const home of homes) {
    const root = join(home, 'dsh-runtimes')
    const names = ['dsh-primary-runtime']
    try {
      for (const name of readdirSync(root)) names.push(name)
    } catch {
      // Missing runtime directories are normal outside the desktop installation.
    }
    for (const name of names) {
      const runtime = join(root, name)
      const pythonDir = join(runtime, 'dependencies', 'python')
      const executables =
        process.platform === 'win32'
          ? [join(pythonDir, 'python.exe')]
          : [join(pythonDir, 'bin', 'python3'), join(pythonDir, 'bin', 'python')]
      for (const executable of executables) {
        const key = process.platform === 'win32' ? executable.toLowerCase() : executable
        if (!seen.has(key)) {
          seen.add(key)
          candidates.push(executable)
        }
      }
    }
  }
  return candidates
}

function pythonCandidates(override) {
  const raw = []
  if (typeof override === 'string' && override.trim() !== '') raw.push(override.trim())
  for (const name of ['DSH_PYTHON_EXECUTABLE', 'PYTHON_EXECUTABLE', 'PYTHON']) {
    const value = process.env[name]
    if (typeof value === 'string' && value.trim() !== '') raw.push(value.trim())
  }
  raw.push(...dedicatedRuntimes())
  raw.push(...(process.platform === 'win32' ? ['python.exe', 'python'] : ['python3', 'python']))
  const seen = new Set()
  return raw.filter((candidate) => {
    const key = process.platform === 'win32' ? candidate.toLowerCase() : candidate
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

function abortError() {
  const error = new Error('图片扫描已取消。')
  error.name = 'AbortError'
  return error
}

function capture(executable, args, options = {}) {
  const { input, signal, timeoutMs, maxStdout = 16 * 1024 * 1024, maxStderr = 512 * 1024 } = options
  return new Promise((resolvePromise, rejectPromise) => {
    if (signal?.aborted) {
      rejectPromise(abortError())
      return
    }
    let child
    try {
      child = spawn(executable, args, {
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          PYTHONDONTWRITEBYTECODE: '1',
        },
      })
    } catch (error) {
      rejectPromise(error)
      return
    }

    let settled = false
    let stdout = []
    let stderr = []
    let stdoutBytes = 0
    let stderrBytes = 0
    let timer
    let exceeded

    const cleanup = () => {
      if (timer !== undefined) clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    }
    const settle = (error, value) => {
      if (settled) return
      settled = true
      cleanup()
      if (error) rejectPromise(error)
      else resolvePromise(value)
    }
    const onAbort = () => {
      exceeded = abortError()
      child.kill()
    }

    if (signal !== undefined) signal.addEventListener('abort', onAbort, { once: true })
    if (timeoutMs !== undefined) {
      timer = setTimeout(() => {
        exceeded = new Error('Python 处理超时。')
        child.kill()
      }, timeoutMs)
      timer.unref?.()
    }

    child.on('error', (error) => {
      settle(error)
    })
    child.stdout.on('data', (chunk) => {
      stdoutBytes += chunk.length
      if (stdoutBytes > maxStdout) {
        exceeded = new Error('图片扫描返回的数据过大。')
        child.kill()
        return
      }
      stdout.push(chunk)
    })
    child.stderr.on('data', (chunk) => {
      stderrBytes += chunk.length
      if (stderrBytes <= maxStderr) stderr.push(chunk)
    })
    child.stdin.on('error', () => {
      // The child may exit before consuming a small job; the close event reports it.
    })
    child.on('close', (code, termSignal) => {
      if (exceeded !== undefined) {
        settle(exceeded)
        return
      }
      settle(undefined, {
        code,
        signal: termSignal,
        stdout: Buffer.concat(stdout).toString('utf8'),
        stderr: Buffer.concat(stderr).toString('utf8'),
      })
    })

    if (typeof input === 'string') {
      child.stdin.end(input, 'utf8')
    } else {
      child.stdin.end()
    }
  })
}

async function probePython(candidate, signal) {
  if (
    (candidate.includes(sep) || candidate.includes('/') || (process.platform === 'win32' && candidate.includes(':')))
    && !existsSync(candidate)
  ) {
    throw new Error('文件不存在')
  }
  const result = await capture(candidate, [SCAN_SCRIPT, '--probe'], {
    signal,
    timeoutMs: 20000,
    maxStdout: 1024 * 1024,
  })
  if (result.code !== 0) {
    const detail = (result.stderr || result.stdout).trim().split(/\r?\n/).at(-1) || `exit ${result.code}`
    throw new Error(detail)
  }
  const info = JSON.parse(result.stdout)
  if (info.ok !== true) throw new Error('probe failed')
  return info
}

async function discoverPython(override, signal) {
  if (!existsSync(SCAN_SCRIPT)) fail(`插件缺少扫描脚本：${SCAN_SCRIPT}`)
  const attempts = []
  for (const candidate of pythonCandidates(override)) {
    try {
      const info = await probePython(candidate, signal)
      return { executable: candidate, info }
    } catch (error) {
      if (error?.name === 'AbortError' || signal?.aborted) throw error
      attempts.push(`${candidate}: ${error.message}`)
    }
  }
  const detail = attempts.slice(0, 5).join('；')
  throw new Error(
    `找不到可用的 Python 3 + Pillow + NumPy。DSH 桌面版通常自带 Python 运行时；否则请安装它们，或在启动 DSH 前用环境变量 PYTHON_EXECUTABLE 指定解释器路径。已尝试：${detail || '无'}`,
  )
}

function renderResult(_args, value) {
  const files = Array.isArray(value?.files) ? value.files : []
  const errors = Array.isArray(value?.errors) ? value.errors : []
  const count = Number.isInteger(value?.count) ? value.count : files.length
  const output = typeof value?.output === 'string' ? value.output : ''
  const lines = []
  if (value?.kind === 'folder') {
    lines.push(`已扫描 ${count} 张图片，保存到文件夹：${output}`)
  } else {
    lines.push(`已扫描 ${count} 张图片，输出：${output}`)
  }
  if (errors.length > 0) {
    lines[0] += `；另有 ${errors.length} 张失败`
  }
  for (const file of files.slice(0, 24)) {
    const name = basename(file.output)
    const color =
      Number.isInteger(file.colorRegions) && file.colorRegions > 0
        ? `，保留 ${file.colorRegions} 个彩色区域`
        : ''
    lines.push(`- ${name}（${file.width}×${file.height}${color}）`)
  }
  if (files.length > 24) lines.push(`…其余 ${files.length - 24} 张已保存。`)
  for (const error of errors.slice(0, 10)) {
    lines.push(`失败：${basename(error.input)}：${error.message}`)
  }
  if (errors.length > 10) lines.push(`…另有 ${errors.length - 10} 条失败记录。`)
  return [{ type: 'text', text: lines.join('\n') }]
}

export const name = 'doc-scan'
export const inject = ['tools']

export function apply(ctx, config = {}) {
  const pythonOverride = typeof config?.python === 'string' ? config.python : undefined
  let resolvedPython
  let pendingPython

  const findPython = (signal) => {
    if (resolvedPython !== undefined) return Promise.resolve(resolvedPython)
    if (pendingPython === undefined) {
      pendingPython = discoverPython(pythonOverride, signal)
        .then((info) => {
          resolvedPython = info
          return info
        })
        .finally(() => {
          pendingPython = undefined
        })
    }
    return pendingPython
  }

  ctx.tools.register({
    name: 'scan_image',
    host: 'independent',
    description: TOOL_DESCRIPTION,
    parameters: PARAMETERS,
    output: {
      schema: OUTPUT_SCHEMA,
      render: renderResult,
    },
    async execute(rawArgs, exec) {
      const args = validateArguments(rawArgs)
      const cwd = currentDirectory(ctx, exec)
      const python = await findPython(exec.signal)
      const job = {
        input: resolveUserPath(args.input, cwd),
        max_edge: args.maxEdge,
        quality: args.quality,
        keep_color: args.keepColor,
        format: args.format,
        overwrite: args.overwrite,
      }
      if (args.output !== undefined) job.output = resolveUserPath(args.output, cwd)
      const result = await capture(python.executable, [SCAN_SCRIPT], {
        input: JSON.stringify(job),
        signal: exec.signal,
        maxStdout: 32 * 1024 * 1024,
        maxStderr: 1024 * 1024,
      })
      let payload
      try {
        payload = JSON.parse(result.stdout)
      } catch {
        const detail = (result.stderr || result.stdout).trim().slice(-4000)
        fail(`扫描脚本没有返回有效结果。${detail ? `\n${detail}` : ''}`)
      }
      if (result.code !== 0 || payload?.ok !== true) {
        const message = typeof payload?.error === 'string' ? payload.error : (result.stderr || '').trim().slice(-4000)
        fail(message || `扫描失败（退出码 ${result.code}）。`)
      }
      return payload
    },
  })
}
