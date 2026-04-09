import {
  AutoProcessor,
  Gemma4ForConditionalGeneration,
  TextStreamer,
  load_image,
  read_audio,
  type PreTrainedModel,
  type Processor,
} from "@huggingface/transformers";

const $ = <T extends HTMLElement>(id: string) =>
  document.getElementById(id) as T;

const modelSelect = $<HTMLSelectElement>("model-select");
const loadBtn = $<HTMLButtonElement>("load-btn");
const progressBar = $<HTMLDivElement>("progress-bar");
const status = $<HTMLDivElement>("status");
const userInput = $<HTMLTextAreaElement>("user-input");
const sendBtn = $<HTMLButtonElement>("send-btn");
const output = $<HTMLDivElement>("output");
const imageInput = $<HTMLInputElement>("image-input");
const audioInput = $<HTMLInputElement>("audio-input");
const clearMediaBtn = $<HTMLButtonElement>("clear-media-btn");

let model: PreTrainedModel | null = null;
let processor: Processor | null = null;
let loadedModelId = "";

function setStatus(text: string) {
  status.textContent = text;
}

function setProgress(pct: number) {
  progressBar.style.width = `${pct}%`;
}

function setChat(enabled: boolean) {
  userInput.disabled = !enabled;
  sendBtn.disabled = !enabled;
  imageInput.disabled = !enabled;
  audioInput.disabled = !enabled;
  clearMediaBtn.disabled = !enabled;
}

async function loadModel() {
  const modelId = modelSelect.value;

  if (modelId === loadedModelId) return;

  loadBtn.disabled = true;
  setChat(false);
  setProgress(0);
  setStatus("モデルをロード中...");

  // 既存モデルを解放
  if (model) {
    (model as PreTrainedModel & { dispose?: () => void }).dispose?.();
    model = null;
    processor = null;
    loadedModelId = "";
  }

  try {
    processor = await AutoProcessor.from_pretrained(modelId);

    // 複数ファイルを並行DLするため、ファイル別のprogressをそのまま使うと
    // バーが進んだり戻ったりする。バイト単位で合算して全体%を出す。
    const fileProgress = new Map<string, { loaded: number; total: number }>();

    model = await Gemma4ForConditionalGeneration.from_pretrained(modelId, {
      dtype: "q4f16",
      device: "webgpu",
      progress_callback: (info: {
        status: string;
        file?: string;
        loaded?: number;
        total?: number;
      }) => {
        if (info.status !== "progress" || !info.file) return;
        fileProgress.set(info.file, {
          loaded: info.loaded ?? 0,
          total: info.total ?? 0,
        });
        let loaded = 0;
        let total = 0;
        for (const f of fileProgress.values()) {
          loaded += f.loaded;
          total += f.total;
        }
        const pct = total > 0 ? (loaded / total) * 100 : 0;
        setProgress(pct);
        setStatus(
          `ダウンロード中... ${pct.toFixed(1)}% (${fileProgress.size} files)`
        );
      },
    });

    loadedModelId = modelId;
    setProgress(100);
    setStatus("ロード完了");
    setChat(true);
  } catch (e) {
    setStatus(`エラー: ${e instanceof Error ? e.message : String(e)}`);
    setProgress(0);
  } finally {
    loadBtn.disabled = false;
  }
}

// バッファ + rAFで描画を間引き、長文時に描画が滞らないようにする
function createStreamRenderer(target: HTMLElement) {
  let buffer = "";
  let scheduled = false;

  const flush = () => {
    scheduled = false;
    if (!buffer) return;
    target.append(buffer);
    buffer = "";
    target.scrollTop = target.scrollHeight;
  };

  return {
    write(text: string) {
      buffer += text;
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(flush);
      }
    },
    finish() {
      flush();
    },
  };
}

async function generate() {
  if (!model || !processor) return;

  const text = userInput.value.trim();
  if (!text) return;

  const imageFile = imageInput.files?.[0];
  const audioFile = audioInput.files?.[0];

  setChat(false);
  output.textContent = "";

  const renderer = createStreamRenderer(output);
  const tokenizer = (processor as Processor & { tokenizer: any }).tokenizer;

  try {
    let inputs: Record<string, unknown>;

    if (imageFile || audioFile) {
      // マルチモーダル: processor経由で前処理
      const content: Array<{ type: string; text?: string }> = [];
      if (imageFile) content.push({ type: "image" });
      if (audioFile) content.push({ type: "audio" });
      content.push({ type: "text", text });

      const messages = [{ role: "user", content }];

      const prompt = (
        processor as Processor & { apply_chat_template: Function }
      ).apply_chat_template(messages, {
        add_generation_prompt: true,
      }) as string;

      const imageUrl = imageFile ? URL.createObjectURL(imageFile) : null;
      const audioUrl = audioFile ? URL.createObjectURL(audioFile) : null;

      try {
        const image = imageUrl ? await load_image(imageUrl) : null;
        // Gemmaのオーディオ前処理は16kHzが標準
        const audio = audioUrl ? await read_audio(audioUrl, 16000) : null;

        inputs = await (processor as unknown as Function)(prompt, image, audio, {
          add_special_tokens: false,
        });
      } finally {
        if (imageUrl) URL.revokeObjectURL(imageUrl);
        if (audioUrl) URL.revokeObjectURL(audioUrl);
      }
    } else {
      // テキストのみ: tokenizer直接
      const messages = [{ role: "user", content: text }];

      const prompt = tokenizer.apply_chat_template(messages, {
        tokenize: false,
        add_generation_prompt: true,
      }) as string;

      inputs = tokenizer(prompt, { add_special_tokens: false });
    }

    const streamer = new TextStreamer(tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (chunk: string) => renderer.write(chunk),
    });

    await (model as PreTrainedModel & { generate: Function }).generate({
      ...inputs,
      max_new_tokens: 1024,
      do_sample: false,
      streamer,
    });
  } catch (e) {
    renderer.write(`\n[エラー] ${e instanceof Error ? e.message : String(e)}`);
  } finally {
    renderer.finish();
    setChat(true);
  }
}

function clearMedia() {
  imageInput.value = "";
  audioInput.value = "";
}

// textareaを内容に応じて自動リサイズ（max-heightはCSS側で制御）
function autoResizeTextarea() {
  userInput.style.height = "auto";
  userInput.style.height = `${userInput.scrollHeight}px`;
}

loadBtn.addEventListener("click", loadModel);
sendBtn.addEventListener("click", generate);
clearMediaBtn.addEventListener("click", clearMedia);
userInput.addEventListener("input", autoResizeTextarea);
userInput.addEventListener("keydown", (e) => {
  // IME変換確定のEnterは無視（日本語入力対応）
  if (e.key !== "Enter" || e.isComposing || e.keyCode === 229) return;
  // Cmd+Enter (Mac) または Ctrl+Enter (Win/Linux) で送信
  if (!e.metaKey && !e.ctrlKey) return;
  e.preventDefault();
  if (!sendBtn.disabled) generate();
});
