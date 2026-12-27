/**
 * DSH Host-only bundle: expose the local ANT NEST Python engine as tools.
 *
 * The bundle has no dependency on DSH runtime packages. It spawns the
 * project's own Python environment (`.venv`) with `python -m ant_nest`.
 */

import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ensureBackend, inspectSetup } from './bootstrap.js';

export const name = 'ant-nest-dsh';
export const inject = ['tools'];

const pluginDir = dirname(fileURLToPath(import.meta.url));
const DEFAULT_TIMEOUT_MS = 1_800_000;
const MAX_OUTPUT_CHARS = 12_000;

function positiveTimeout(value, fallback) {
  if (value === undefined) return fallback;
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new Error('ANT NEST: timeoutMs 必须是正数');
  }
  return Math.trunc(value);
}

function resolveProject(config) {
  const explicit = config.projectRoot ?? process.env.ANT_NEST_HOME;
  const candidates = [];
  if (typeof explicit === 'string' && explicit.trim() !== '') {
    candidates.push(resolve(explicit.trim()));
  }
  // dsh-plugin/ sits inside the ANT NEST repository. A linked local install
  // therefore finds the project without machine-specific configuration.
  candidates.push(resolve(pluginDir, '..'));
  candidates.push(process.cwd());
  for (const candidate of candidates) {
    if (
      existsSync(join(candidate, 'pyproject.toml'))
      && existsSync(join(candidate, 'src', 'ant_nest'))
    ) {
      return candidate;
    }
  }
  throw new Error(
    'ANT NEST: 找不到项目根目录。请设置环境变量 ANT_NEST_HOME 或在 DSH 插件配置中设置 projectRoot。',
  );
}

function resolvePython(config, projectRoot) {
  const configured = config.pythonPath ?? process.env.ANT_NEST_PYTHON;
  if (typeof configured === 'string' && configured.trim() !== '') {
    const value = configured.trim();
    return isAbsolute(value) ? value : resolve(projectRoot, value);
  }
  const venvPython = join(
    projectRoot,
    '.venv',
    process.platform === 'win32' ? 'Scripts' : 'bin',
    process.platform === 'win32' ? 'python.exe' : 'python',
  );
  if (existsSync(venvPython)) return venvPython;
  return process.platform === 'win32' ? 'python' : 'python3';
}

function createRuntime(config) {
  const settings = config ?? {};
  const projectRoot = resolveProject(settings);
  const configured = settings.pythonPath ?? process.env.ANT_NEST_PYTHON;
  const configuredPython = typeof configured === 'string' && configured.trim() !== ''
    ? (isAbsolute(configured.trim()) ? configured.trim() : resolve(projectRoot, configured.trim()))
    : undefined;
  let pythonPath = configuredPython ?? resolvePython(settings, projectRoot);
  const timeoutMs = positiveTimeout(settings.timeoutMs, DEFAULT_TIMEOUT_MS);
  const env = {
    ...process.env,
    PYTHONUTF8: '1',
    // Keep CLI stdout compact for the model. Detailed logs still go to data/logs.
    ANT_LOG_TO_CONSOLE: 'false',
  };
  let readyPromise;

  function ensureReady(signal) {
    if (!readyPromise) {
      readyPromise = ensureBackend({
        projectRoot,
        configuredPython,
        timeoutMs,
        signal,
        env,
      }).then((state) => {
        pythonPath = state.pythonPath;
        return state;
      }, (error) => {
        readyPromise = undefined;
        throw error;
      });
    }
    return readyPromise;
  }

  async function runCli(args, signal) {
    await ensureReady(signal);
    return new Promise((resolvePromise, rejectPromise) => {
      execFile(
        pythonPath,
        ['-m', 'ant_nest', ...args],
        {
          cwd: projectRoot,
          env,
          encoding: 'utf8',
          timeout: timeoutMs,
          maxBuffer: 8 * 1024 * 1024,
          windowsHide: true,
          signal,
        },
        (error, stdout, stderr) => {
          if (error && (error.name === 'AbortError' || signal?.aborted)) {
            rejectPromise(error);
            return;
          }
          if (error && typeof error.code === 'string') {
            rejectPromise(new Error(
              `ANT NEST 无法启动 Python（${pythonPath}）：${error.message}`,
            ));
            return;
          }
          const code = error && typeof error.code === 'number' ? error.code : error ? 1 : 0;
          resolvePromise({
            code,
            timedOut: Boolean(error && error.killed),
            signal: error?.signal ?? null,
            stdout: String(stdout ?? ''),
            stderr: String(stderr ?? ''),
          });
        },
      );
    });
  }

  return { projectRoot, get pythonPath() { return pythonPath; }, timeoutMs, runCli, ensureReady };
}

function clip(text) {
  if (text.length <= MAX_OUTPUT_CHARS) return text;
  return `${text.slice(0, MAX_OUTPUT_CHARS)}\n…（输出过长，已截断）`;
}

function outputText(stdout, stderr) {
  const parts = [];
  const out = stdout.trim();
  const err = stderr.trim();
  if (out) parts.push(out);
  if (err) parts.push(`[stderr]\n${err}`);
  return clip(parts.join('\n') || '（ANT NEST 没有输出）');
}

function failMessage(result, label) {
  if (result.timedOut) {
    return `${label}超时（timeoutMs）。目标可能仍在运行；请用 ant_nest_status 查看状态。\n${outputText(result.stdout, result.stderr)}`;
  }
  return `${label}失败（exit ${result.code}）。\n${outputText(result.stdout, result.stderr)}`;
}

function ensureString(value, field, { required = true } = {}) {
  if (value === undefined && !required) return undefined;
  if (typeof value !== 'string' || value.trim() === '') {
    throw new Error(`ANT NEST: 参数 ${field} 必须是非空字符串`);
  }
  if (value.length > 20_000) {
    throw new Error(`ANT NEST: 参数 ${field} 过长`);
  }
  return value.trim();
}

function optionalBudget(value, field) {
  if (value === undefined) return undefined;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new Error(`ANT NEST: 参数 ${field} 必须是非负数字`);
  }
  return value;
}

function optionalTokens(value, field) {
  if (value === undefined) return undefined;
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`ANT NEST: 参数 ${field} 必须是非负整数`);
  }
  return value;
}

const OUTPUT = {
  schema: { type: 'string' },
  render: (_args, value) => [{ type: 'text', text: String(value) }],
};

const HOST = 'independent';

export function apply(ctx, config = {}) {
  const runtime = createRuntime(config);
  const { timeoutMs } = runtime;

  async function runGoal(cliArgs, exec, label) {
    const result = await runtime.runCli(cliArgs, exec.signal);
    if (result.code === 0) return outputText(result.stdout, result.stderr);
    if (result.code === 2) {
      return `ANT NEST 已暂停（预算不足或需追加预算）。\n${outputText(result.stdout, result.stderr)}`;
    }
    throw new Error(failMessage(result, label));
  }

  const runTool = {
    name: 'ant_nest_run',
    host: HOST,
    timeoutMs,
    isConcurrencySafe: () => false,
    description:
      '运行一个 ANT NEST 目标并等待完成。蚁后使用 DeepSeek 拆解、验收和综合；工蚁优先用本地 Ollama，回退 DeepSeek 云端。'
      + '默认 mode=fast（一次直答，最快上手）；也可用 balanced（本地单任务，必要时云端审核）/deep（精简规划+本地执行+关键最终检查）。'
      + '未安装 Ollama 时会自动只走 DeepSeek 云端工蚁，不要求本地模型。首次调用会自动创建 Python 环境并准备 .env。'
      + '可能产生真实模型费用，可用 budget_usd/token_budget/api_call_budget 限制；返回目标 ID、任务进度、最终结果和已记账成本。'
      + '如果返回已暂停（预算），可调用 ant_nest_resume 追加预算后恢复。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal: { type: 'string', description: '要用 ANT NEST 完成的目标（自然语言）。' },
        budget_usd: { type: 'number', description: '可选。本次目标的美元预算上限，0 表示不限。' },
        token_budget: { type: 'integer', description: '可选。本次目标的 Token 预算上限，0 表示不限。' },
        no_cloud_workers: { type: 'boolean', description: '可选。为 true 时禁止云端工蚁，只使用本地 Ollama。' },
        mode: { type: 'string', enum: ['fast', 'balanced', 'deep', 'legacy'], description: '可选。执行模式，默认 fast；balanced/deep 适合更复杂的任务，legacy 保留旧调用结构。' },
        api_call_budget: { type: 'integer', description: '可选。本目标云端 API 尝试次数硬上限（0=不限；默认按模式 1/2/3）。' },
      },
      required: ['goal'],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goal = ensureString(args.goal, 'goal');
      const budget = optionalBudget(args.budget_usd, 'budget_usd');
      const tokens = optionalTokens(args.token_budget, 'token_budget');
      const apiCallBudget = optionalTokens(args.api_call_budget, 'api_call_budget');
      const mode = args.mode ?? 'fast';
      const cliArgs = ['run', goal];
      if (budget !== undefined) cliArgs.push('--budget-usd', String(budget));
      if (tokens !== undefined) cliArgs.push('--token-budget', String(tokens));
      if (args.no_cloud_workers === true) cliArgs.push('--no-cloud-workers');
      if (!['fast', 'balanced', 'deep', 'legacy'].includes(mode)) {
        throw new Error('ANT NEST: 参数 mode 只能是 fast、balanced、deep 或 legacy');
      }
      cliArgs.push('--mode', mode);
      if (apiCallBudget !== undefined) cliArgs.push('--api-call-budget', String(apiCallBudget));
      return runGoal(cliArgs, exec, 'ANT NEST 运行');
    },
  };

  const demoTool = {
    name: 'ant_nest_demo',
    host: HOST,
    timeoutMs: Math.min(timeoutMs, 300_000),
    isConcurrencySafe: () => false,
    description:
      '用固定假响应的 offline_demo Provider 运行 ANT NEST 离线演示，不联网、不需要 API Key、不产生模型费用。'
      + '用于验证 DSH 插件到 ANT NEST 的调用链路和完整流程；结果明确标注为演示。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal: { type: 'string', description: '演示目标（自然语言）。' },
      },
      required: ['goal'],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goal = ensureString(args.goal, 'goal');
      return runGoal(
        ['--env-file', 'config/demo.env', 'run', goal],
        exec,
        'ANT NEST 离线演示',
      );
    },
  };

  const statusTool = {
    name: 'ant_nest_status',
    host: HOST,
    timeoutMs: Math.min(timeoutMs, 120_000),
    isConcurrencySafe: () => true,
    description: '查看 ANT NEST 目标状态：省略 goal_id 时列出最近目标；提供 goal_id 时显示状态、预算、任务和最终交付物路径。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal_id: { type: 'string', description: '可选。ANT NEST 目标 ID。' },
      },
      required: [],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goalId = ensureString(args.goal_id, 'goal_id', { required: false });
      const cliArgs = goalId ? ['status', goalId] : ['status', '--limit', '10'];
      const result = await runtime.runCli(cliArgs, exec.signal);
      if (result.code !== 0) throw new Error(failMessage(result, 'ANT NEST 状态查询'));
      return outputText(result.stdout, result.stderr);
    },
  };

  const exportTool = {
    name: 'ant_nest_export',
    host: HOST,
    timeoutMs: Math.min(timeoutMs, 120_000),
    isConcurrencySafe: () => true,
    description: '把指定 ANT NEST 目标导出为 Markdown（默认）或 JSON 报告，写入项目 data/exports 目录，并返回文件路径。不需要 API Key。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal_id: { type: 'string', description: '要导出的 ANT NEST 目标 ID。' },
        format: { type: 'string', enum: ['md', 'json'], description: '可选。报告格式，默认 md。' },
      },
      required: ['goal_id'],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goalId = ensureString(args.goal_id, 'goal_id');
      const format = args.format === undefined ? 'md' : args.format;
      if (format !== 'md' && format !== 'json') {
        throw new Error('ANT NEST: 参数 format 只能是 md 或 json');
      }
      const result = await runtime.runCli(['export', goalId, '--format', format], exec.signal);
      if (result.code !== 0) throw new Error(failMessage(result, 'ANT NEST 导出'));
      return outputText(result.stdout, result.stderr);
    },
  };

  const resumeTool = {
    name: 'ant_nest_resume',
    host: HOST,
    timeoutMs,
    isConcurrencySafe: () => false,
    description:
      '恢复一个因预算不足而暂停的 ANT NEST 目标。可追加美元/Token 预算、取消预算上限，或在不改预算的情况下继续（用于中断恢复）。'
      + 'add_budget_usd 与 usd_unlimited 不能同时使用；add_budget_tokens 与 tokens_unlimited 不能同时使用；'
      + 'add_api_calls 与 api_calls_unlimited 不能同时使用。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal_id: { type: 'string', description: '要恢复的 ANT NEST 目标 ID。' },
        add_budget_usd: { type: 'number', description: '可选。追加的美元预算（非负）。' },
        add_budget_tokens: { type: 'integer', description: '可选。追加的 Token 预算（非负整数）。' },
        usd_unlimited: { type: 'boolean', description: '可选。为 true 时取消美元预算上限。' },
        tokens_unlimited: { type: 'boolean', description: '可选。为 true 时取消 Token 预算上限。' },
        add_api_calls: { type: 'integer', description: '可选。用户明确追加的云端 API 尝试次数预算（非负整数）。' },
        api_calls_unlimited: { type: 'boolean', description: '可选。为 true 时取消本目标的云端 API 调用次数上限。' },
      },
      required: ['goal_id'],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goalId = ensureString(args.goal_id, 'goal_id');
      const addUsd = optionalBudget(args.add_budget_usd, 'add_budget_usd');
      const addTokens = optionalTokens(args.add_budget_tokens, 'add_budget_tokens');
      const addApiCalls = optionalTokens(args.add_api_calls, 'add_api_calls');
      if (args.usd_unlimited === true && addUsd !== undefined) {
        throw new Error('ANT NEST: add_budget_usd 与 usd_unlimited 不能同时使用');
      }
      if (args.tokens_unlimited === true && addTokens !== undefined) {
        throw new Error('ANT NEST: add_budget_tokens 与 tokens_unlimited 不能同时使用');
      }
      if (args.api_calls_unlimited === true && addApiCalls !== undefined) {
        throw new Error('ANT NEST: add_api_calls 与 api_calls_unlimited 不能同时使用');
      }
      const cliArgs = ['resume', goalId];
      if (addUsd !== undefined) cliArgs.push('--add-budget-usd', String(addUsd));
      if (args.usd_unlimited === true) cliArgs.push('--usd-unlimited');
      if (addTokens !== undefined) cliArgs.push('--add-budget-tokens', String(addTokens));
      if (args.tokens_unlimited === true) cliArgs.push('--tokens-unlimited');
      if (addApiCalls !== undefined) cliArgs.push('--add-api-calls', String(addApiCalls));
      if (args.api_calls_unlimited === true) cliArgs.push('--api-calls-unlimited');
      return runGoal(cliArgs, exec, 'ANT NEST 恢复');
    },
  };

  const usageTool = {
    name: 'ant_nest_usage',
    host: HOST,
    timeoutMs: Math.min(timeoutMs, 120_000),
    isConcurrencySafe: () => true,
    description: '查看指定 ANT NEST 目标的 V0.3 Token 统计：按用途/Provider 的云端输入/输出/缓存命中/未命中 Token、实际费用和本地调用；不调用模型。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        goal_id: { type: 'string', description: '要查看用量的 ANT NEST 目标 ID。' },
        as_json: { type: 'boolean', description: '可选。为 true 时输出 JSON。' },
      },
      required: ['goal_id'],
    },
    output: OUTPUT,
    async execute(args, exec) {
      const goalId = ensureString(args.goal_id, 'goal_id');
      const cliArgs = ['usage', goalId];
      if (args.as_json === true) cliArgs.push('--json');
      const result = await runtime.runCli(cliArgs, exec.signal);
      if (result.code !== 0) throw new Error(failMessage(result, 'ANT NEST 用量查询'));
      return outputText(result.stdout, result.stderr);
    },
  };

  const setupTool = {
    name: 'ant_nest_setup',
    host: HOST,
    timeoutMs,
    isConcurrencySafe: () => false,
    description:
      '鱼群开箱即用向导：首次调用自动创建 .venv、安装 ANT NEST Python 依赖并生成 .env；'
      + '只读检测 DEEPSEEK_API_KEY 是否已填写（不会读取或回显 Key）。'
      + 'Ollama 完全可选，未安装时会自动使用云端工蚁。首次安装依赖可能需要几分钟。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {},
      required: [],
    },
    output: OUTPUT,
    async execute(_args, exec) {
      let state;
      try {
        state = await runtime.ensureReady(exec.signal);
      } catch (error) {
        throw new Error(`鱼群初始化失败：${error.message || error}`);
      }
      const setup = inspectSetup(runtime.projectRoot);
      const lines = [
        '鱼群环境准备状态：',
        `- Python 后端：${state.pythonPath}${state.bootstrapped ? '（刚刚完成自动安装）' : '（已就绪）'}`,
        `- 配置文件：${state.envPath}${state.envCreated ? '（已从模板创建）' : ''}`,
        '- 默认模式：FAST（一次直答）；复杂任务可指定 mode=balanced 或 mode=deep。',
        '- Ollama 是可选项；未安装时自动使用 DeepSeek 云端工蚁（可能产生 API 费用）。',
      ];
      if (!setup.deepseekKeyConfigured) {
        lines.push(
          '',
          '还差最后一步：请用记事本或编辑器打开上面的 .env 文件，把 DEEPSEEK_API_KEY= 后面填上你的 DeepSeek API Key。',
          '保存后再次调用 ant_nest_setup 验证，或直接调用 ant_nest_run 开始使用。',
        );
        return lines.join('\n');
      }
      const doctor = await runtime.runCli(['doctor'], exec.signal);
      lines.push('', '已检测到 DEEPSEEK_API_KEY（值已隐藏）。环境检查：', outputText(doctor.stdout, doctor.stderr));
      if (doctor.code !== 0) {
        lines.push('', '环境检查仍有未通过项，请按上面的提示修复后重试 ant_nest_setup。');
      } else {
        lines.push('', '环境已就绪。可以调用 ant_nest_run 开始使用。');
      }
      return lines.join('\n');
    },
  };

  for (const tool of [runTool, demoTool, statusTool, exportTool, resumeTool, usageTool, setupTool]) {
    ctx.effect(() => ctx.tools.register(tool));
  }
}
