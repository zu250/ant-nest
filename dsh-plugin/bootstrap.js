/**
 * Zero-config backend bootstrap for the 鱼群 DSH plugin.
 *
 * First use finds a system Python 3.11+, creates the project's .venv,
 * installs its editable dependencies, and copies .env.example to .env when
 * missing. It never overwrites an existing .env and never reads out secrets.
 */

import { execFile } from 'node:child_process';
import { copyFileSync, existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import process from 'node:process';

export const MIN_PYTHON = [3, 11];
export const DEFAULT_BOOTSTRAP_TIMEOUT_MS = 10 * 60 * 1000;

function exec(command, args, { cwd, env, timeoutMs, signal } = {}) {
  return new Promise((resolve) => {
    execFile(
      command,
      args,
      {
        cwd,
        env,
        encoding: 'utf8',
        timeout: timeoutMs,
        maxBuffer: 16 * 1024 * 1024,
        windowsHide: true,
        signal,
      },
      (error, stdout, stderr) => {
        const code = error && typeof error.code === 'number' ? error.code : error ? 1 : 0;
        resolve({
          code,
          stdout: String(stdout ?? ''),
          stderr: String(stderr ?? ''),
          timedOut: Boolean(error && error.killed),
          error,
        });
      },
    );
  });
}

function tail(text, limit = 1600) {
  const value = String(text || '').trim();
  return value.length <= limit ? value : `…${value.slice(-limit)}`;
}

function failure(prefix, result) {
  const detail = [result.error?.message, result.stderr, result.stdout]
    .filter(Boolean)
    .map((part) => tail(part))
    .join('\n');
  return new Error(detail ? `${prefix}\n${detail}` : prefix);
}

export function venvPythonPath(projectRoot) {
  return join(
    projectRoot,
    '.venv',
    process.platform === 'win32' ? 'Scripts' : 'bin',
    process.platform === 'win32' ? 'python.exe' : 'python',
  );
}

export function pythonCandidates() {
  if (process.platform === 'win32') {
    return [
      { command: 'py', args: ['-3.11'] },
      { command: 'py', args: ['-3'] },
      { command: 'python', args: [] },
      { command: 'python3', args: [] },
    ];
  }
  return [
    { command: 'python3', args: [] },
    { command: 'python', args: [] },
  ];
}

async function probePython(candidate, env, timeoutMs) {
  const result = await exec(
    candidate.command,
    [
      ...candidate.args,
      '-c',
      'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")',
    ],
    { env, timeoutMs: Math.min(timeoutMs, 20_000) },
  );
  if (result.code !== 0) return null;
  const [major, minor] = result.stdout.trim().split('.').map(Number);
  if (!Number.isFinite(major) || !Number.isFinite(minor)) return null;
  if (major > MIN_PYTHON[0] || (major === MIN_PYTHON[0] && minor >= MIN_PYTHON[1])) {
    return { ...candidate, version: `${major}.${minor}` };
  }
  return null;
}

export async function findSystemPython({ env = process.env, timeoutMs = 20_000 } = {}) {
  for (const candidate of pythonCandidates()) {
    const found = await probePython(candidate, env, timeoutMs);
    if (found) return found;
  }
  throw new Error(
    '鱼群需要 Python 3.11 或更高版本。请先从 https://www.python.org/downloads/ 安装 Python，'
    + '安装时勾选“Add python.exe to PATH”，然后重试 ant_nest_setup。',
  );
}

export function ensureEnvFile(projectRoot) {
  const envPath = join(projectRoot, '.env');
  const examplePath = join(projectRoot, '.env.example');
  let created = false;
  if (!existsSync(envPath) && existsSync(examplePath)) {
    copyFileSync(examplePath, envPath);
    created = true;
  }
  return { envPath, envCreated: created, envExists: existsSync(envPath) };
}

function configuredValue(projectRoot) {
  let value = process.env.DEEPSEEK_API_KEY ?? '';
  if (!value.trim()) {
    try {
      const text = readFileSync(join(projectRoot, '.env'), 'utf8');
      const match = /^[ \t]*DEEPSEEK_API_KEY[ \t]*=[ \t]*(.*?)[ \t]*$/m.exec(text);
      value = match?.[1] ?? '';
    } catch {
      value = '';
    }
  }
  const cleaned = value.trim().replace(/^['"]|['"]$/g, '');
  if (!cleaned || cleaned.toLowerCase() === 'your-api-key' || cleaned.includes('你的')) return false;
  return true;
}

export function inspectSetup(projectRoot) {
  const env = ensureEnvFile(projectRoot);
  return {
    ...env,
    pythonPath: venvPythonPath(projectRoot),
    pythonReady: existsSync(venvPythonPath(projectRoot)),
    deepseekKeyConfigured: configuredValue(projectRoot),
  };
}

export async function ensureBackend({
  projectRoot,
  configuredPython = undefined,
  timeoutMs = DEFAULT_BOOTSTRAP_TIMEOUT_MS,
  signal,
  env = process.env,
}) {
  const envInfo = ensureEnvFile(projectRoot);
  if (configuredPython) {
    if (!existsSync(configuredPython)) {
      throw new Error(`ANT_NEST_PYTHON / pythonPath 指向的 Python 不存在：${configuredPython}`);
    }
    return { pythonPath: configuredPython, bootstrapped: false, ...envInfo };
  }

  const baseEnv = {
    ...env,
    PYTHONUTF8: '1',
    PYTHONUNBUFFERED: '1',
    PIP_DISABLE_PIP_VERSION_CHECK: '1',
  };
  const pythonPath = venvPythonPath(projectRoot);
  const importProbe = 'import ant_nest, pydantic, httpx, aiosqlite, pydantic_settings, dotenv';
  let bootstrapped = false;

  if (existsSync(pythonPath)) {
    const probe = await exec(
      pythonPath,
      ['-c', importProbe],
      { cwd: projectRoot, env: baseEnv, timeoutMs: 60_000, signal },
    );
    if (probe.code === 0) return { pythonPath, bootstrapped, ...envInfo };
    // A partial/corrupted venv from an interrupted install gets repaired below.
  } else {
    const system = await findSystemPython({ env: baseEnv, timeoutMs });
    const create = await exec(
      system.command,
      [...system.args, '-m', 'venv', '.venv'],
      {
        cwd: projectRoot, env: baseEnv,
        timeoutMs: Math.min(Math.max(timeoutMs, 120_000), 300_000), signal,
      },
    );
    if (create.code !== 0) throw failure('创建 .venv 失败：', create);
    if (!existsSync(pythonPath)) throw new Error('创建 .venv 后找不到 Python 可执行文件');
    bootstrapped = true;
  }

  const install = await exec(
    pythonPath,
    [
      '-m', 'pip', 'install', '--disable-pip-version-check',
      '--timeout', '45', '--retries', '1', '--prefer-binary', '-e', '.',
    ],
    {
      cwd: projectRoot, env: baseEnv,
      timeoutMs: Math.min(Math.max(timeoutMs, 300_000), 600_000), signal,
    },
  );
  if (install.code !== 0) throw failure('自动安装 ANT NEST 依赖失败：', install);
  const verify = await exec(
    pythonPath,
    ['-c', importProbe],
    { cwd: projectRoot, env: baseEnv, timeoutMs: 60_000, signal },
  );
  if (verify.code !== 0) throw failure('依赖安装后导入 ANT NEST 失败：', verify);
  bootstrapped = true;
  return { pythonPath, bootstrapped, ...envInfo };
}
