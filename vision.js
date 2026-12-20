importScripts('./ort.wasm.min.js');
/**
 * @nutrilens/image-preprocess
 *
 * Dependency-free image preprocessing and classic computer-vision primitives.
 * All functions operate on a plain `RawImage` record so results are
 * bit-identical in the browser (Canvas/ImageBitmap sources) and in Node
 * (raw RGBA buffers, e.g. decoded with sharp).
 *
 * @typedef {Object} RawImage
 * @property {Uint8ClampedArray|Uint8Array} data  RGBA interleaved, length = width*height*4
 * @property {number} width
 * @property {number} height
 */

// ---------------------------------------------------------------------------
// Decoding (browser only) — Node callers construct RawImage themselves.
// ---------------------------------------------------------------------------

/**
 * The size every photo is analysed at, longest side in pixels.
 *
 * Fixed, and applied in both directions, because segmentation resolves finer
 * structure the more pixels it is given: the same dosa at 499 px is one dish
 * and at 1000 px is a dosa plus a separate "omelette" where its potato filling
 * is, with the dosa's own mass falling 200 g → 80 g. Left to `maxSide` alone,
 * which only ever shrinks, a phone photo (4000 px, capped to this) and a
 * picture saved off a web page (500 px, untouched) went down different paths —
 * so the answer depended on the camera rather than the food.
 */
const ANALYSIS_SIDE = 1280;

/**
 * Decode any browser image source into a RawImage.
 * Applies EXIF orientation (via createImageBitmap) so phone photos are upright.
 *
 * @param {Blob|File|HTMLImageElement|HTMLCanvasElement|ImageBitmap|ImageData} source
 * @param {{maxSide?: number, fitSide?: number}} [opts] `maxSide` only shrinks;
 *   `fitSide` resizes to exactly that longest side, up or down, so the pipeline
 *   sees one resolution whatever the camera produced. Prefer `fitSide`.
 * @returns {Promise<RawImage>}
 */
async function toRawImage(source, opts = {}) {
  if (source && source.data && source.width && source.height) {
    return { data: source.data, width: source.width, height: source.height };
  }
  const bitmapOpts = { imageOrientation: 'from-image' };
  const bitmap = source instanceof ImageBitmap ? source : await createImageBitmap(source, bitmapOpts);
  let { width, height } = bitmap;
  if (opts.fitSide) {
    const s = opts.fitSide / Math.max(width, height);
    width = Math.max(1, Math.round(width * s));
    height = Math.max(1, Math.round(height * s));
  } else if (opts.maxSide && Math.max(width, height) > opts.maxSide) {
    const s = opts.maxSide / Math.max(width, height);
    width = Math.round(width * s);
    height = Math.round(height * s);
  }
  const canvas = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(width, height)
    : Object.assign(document.createElement('canvas'), { width, height });
  canvas.width = width; canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, width, height);
  if (bitmap !== source) bitmap.close?.();
  const { data } = ctx.getImageData(0, 0, width, height);
  return { data, width, height };
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/**
 * Bilinear resize. Matches the conventional align_corners=false sampling used
 * by PIL/torchvision "bilinear", which the shipped models were trained with.
 *
 * @param {RawImage} img
 * @param {number} dstW
 * @param {number} dstH
 * @returns {RawImage}
 */
function resizeBilinear(img, dstW, dstH) {
  const { data: src, width: sw, height: sh } = img;
  if (sw === dstW && sh === dstH) return { data: new Uint8ClampedArray(src), width: sw, height: sh };
  const dst = new Uint8ClampedArray(dstW * dstH * 4);
  const xRatio = sw / dstW, yRatio = sh / dstH;
  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(Math.max((y + 0.5) * yRatio - 0.5, 0), sh - 1);
    const y0 = Math.floor(sy), y1 = Math.min(y0 + 1, sh - 1);
    const fy = sy - y0;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(Math.max((x + 0.5) * xRatio - 0.5, 0), sw - 1);
      const x0 = Math.floor(sx), x1 = Math.min(x0 + 1, sw - 1);
      const fx = sx - x0;
      const i00 = (y0 * sw + x0) * 4, i01 = (y0 * sw + x1) * 4;
      const i10 = (y1 * sw + x0) * 4, i11 = (y1 * sw + x1) * 4;
      const o = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c++) {
        const top = src[i00 + c] * (1 - fx) + src[i01 + c] * fx;
        const bot = src[i10 + c] * (1 - fx) + src[i11 + c] * fx;
        dst[o + c] = top * (1 - fy) + bot * fy;
      }
    }
  }
  return { data: dst, width: dstW, height: dstH };
}

/**
 * Bicubic resize (Catmull-Rom a=-0.5, matching PIL's BICUBIC kernel shape).
 * Swin-Food101 was trained with bicubic resampling; using it at inference
 * time measurably improves parity with the training pipeline vs bilinear.
 *
 * @param {RawImage} img
 * @param {number} dstW
 * @param {number} dstH
 * @returns {RawImage}
 */
function resizeBicubic(img, dstW, dstH) {
  const { data: src, width: sw, height: sh } = img;
  if (sw === dstW && sh === dstH) return { data: new Uint8ClampedArray(src), width: sw, height: sh };
  const dst = new Uint8ClampedArray(dstW * dstH * 4);
  const xRatio = sw / dstW, yRatio = sh / dstH;
  const cubic = (t) => {
    const a = -0.5, at = Math.abs(t);
    if (at <= 1) return (a + 2) * at * at * at - (a + 3) * at * at + 1;
    if (at < 2) return a * at * at * at - 5 * a * at * at + 8 * a * at - 4 * a;
    return 0;
  };
  const wx = new Float32Array(4), wy = new Float32Array(4);
  for (let y = 0; y < dstH; y++) {
    const sy = (y + 0.5) * yRatio - 0.5;
    const y0 = Math.floor(sy), fy = sy - y0;
    for (let k = 0; k < 4; k++) wy[k] = cubic(fy - (k - 1));
    for (let x = 0; x < dstW; x++) {
      const sx = (x + 0.5) * xRatio - 0.5;
      const x0 = Math.floor(sx), fx = sx - x0;
      for (let k = 0; k < 4; k++) wx[k] = cubic(fx - (k - 1));
      const o = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c++) {
        let acc = 0, wsum = 0;
        for (let j = 0; j < 4; j++) {
          const yy = Math.min(Math.max(y0 + j - 1, 0), sh - 1);
          for (let i = 0; i < 4; i++) {
            const xx = Math.min(Math.max(x0 + i - 1, 0), sw - 1);
            const w = wy[j] * wx[i];
            acc += src[(yy * sw + xx) * 4 + c] * w;
            wsum += w;
          }
        }
        dst[o + c] = acc / wsum;
      }
    }
  }
  return { data: dst, width: dstW, height: dstH };
}

/**
 * Resize so the shorter side equals `size`, preserving aspect ratio.
 * @param {RawImage} img
 * @param {number} size
 * @returns {RawImage}
 */
function resizeShortestSide(img, size) {
  const s = size / Math.min(img.width, img.height);
  return resizeBilinear(img, Math.round(img.width * s), Math.round(img.height * s));
}

/**
 * Center crop to (w, h). Image must be at least that large.
 * @param {RawImage} img
 * @param {number} w
 * @param {number} h
 * @returns {RawImage}
 */
function centerCrop(img, w, h) {
  const x0 = Math.floor((img.width - w) / 2);
  const y0 = Math.floor((img.height - h) / 2);
  return crop(img, x0, y0, w, h);
}

/**
 * Crop a rectangle (clamped to bounds).
 * @param {RawImage} img
 * @param {number} x0 @param {number} y0 @param {number} w @param {number} h
 * @returns {RawImage}
 */
function crop(img, x0, y0, w, h) {
  // Clip, do not slide. A negative origin used to be clamped to 0 with the
  // width left alone, so asking for a padded box around a region at the edge of
  // the frame returned a window shifted inwards by the whole pad: a crop meant
  // to be "this chutney bowl plus a margin" came back as the bowl plus a slice
  // of whatever sat beside it, and got classified as that instead.
  const x1 = Math.min(img.width, (x0 | 0) + (w | 0));
  const y1 = Math.min(img.height, (y0 | 0) + (h | 0));
  x0 = Math.max(0, Math.min(img.width - 1, x0 | 0));
  y0 = Math.max(0, Math.min(img.height - 1, y0 | 0));
  w = Math.max(1, x1 - x0);
  h = Math.max(1, y1 - y0);
  const dst = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    const srcOff = ((y0 + y) * img.width + x0) * 4;
    dst.set(img.data.subarray(srcOff, srcOff + w * 4), y * w * 4);
  }
  return { data: dst, width: w, height: h };
}

/**
 * Pad an image on the right/bottom to (w, h) with a constant RGB fill.
 * Used by SAM-style models that expect square padded inputs.
 * @param {RawImage} img
 * @param {number} w @param {number} h
 * @param {[number,number,number]} [fill=[0,0,0]]
 * @returns {RawImage}
 */
function padTo(img, w, h, fill = [0, 0, 0]) {
  const dst = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    dst[i * 4] = fill[0]; dst[i * 4 + 1] = fill[1]; dst[i * 4 + 2] = fill[2]; dst[i * 4 + 3] = 255;
  }
  for (let y = 0; y < img.height; y++) {
    dst.set(img.data.subarray(y * img.width * 4, (y * img.width + img.width) * 4), y * w * 4);
  }
  return { data: dst, width: w, height: h };
}

// ---------------------------------------------------------------------------
// Tensor conversion
// ---------------------------------------------------------------------------

/**
 * Convert a RawImage to a normalized Float32 tensor.
 *
 * @param {RawImage} img
 * @param {Object} [opts]
 * @param {number[]} [opts.mean=[0,0,0]]   Per-channel mean, applied after rescale.
 * @param {number[]} [opts.std=[1,1,1]]    Per-channel std.
 * @param {number}   [opts.rescale=1/255]  Multiplier applied to raw 0-255 values.
 * @param {'nchw'|'nhwc'} [opts.layout='nchw']
 * @returns {{data: Float32Array, dims: number[]}}
 */
function toTensor(img, opts = {}) {
  const { mean = [0, 0, 0], std = [1, 1, 1], rescale = 1 / 255, layout = 'nchw' } = opts;
  const { data, width, height } = img;
  const n = width * height;
  const out = new Float32Array(n * 3);
  if (layout === 'nchw') {
    for (let i = 0; i < n; i++) {
      out[i]         = (data[i * 4]     * rescale - mean[0]) / std[0];
      out[n + i]     = (data[i * 4 + 1] * rescale - mean[1]) / std[1];
      out[2 * n + i] = (data[i * 4 + 2] * rescale - mean[2]) / std[2];
    }
    return { data: out, dims: [1, 3, height, width] };
  }
  for (let i = 0; i < n; i++) {
    out[i * 3]     = (data[i * 4]     * rescale - mean[0]) / std[0];
    out[i * 3 + 1] = (data[i * 4 + 1] * rescale - mean[1]) / std[1];
    out[i * 3 + 2] = (data[i * 4 + 2] * rescale - mean[2]) / std[2];
  }
  return { data: out, dims: [1, height, width, 3] };
}

// ---------------------------------------------------------------------------
// Classic CV primitives (grayscale float planes)
// ---------------------------------------------------------------------------

/**
 * RGBA → single-channel luma plane (Float32, 0-255).
 * @param {RawImage} img
 * @returns {{data: Float32Array, width: number, height: number}}
 */
function toGrayscale(img) {
  const n = img.width * img.height;
  const g = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    g[i] = 0.299 * img.data[i * 4] + 0.587 * img.data[i * 4 + 1] + 0.114 * img.data[i * 4 + 2];
  }
  return { data: g, width: img.width, height: img.height };
}

/**
 * 3x3 Sobel operator. Returns gradient magnitude and per-axis gradients.
 * @param {{data: Float32Array, width: number, height: number}} gray
 * @returns {{mag: Float32Array, gx: Float32Array, gy: Float32Array, width: number, height: number}}
 */
function sobel(gray) {
  const { data, width: w, height: h } = gray;
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h), mag = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const a = data[i - w - 1], b = data[i - w], c = data[i - w + 1];
      const d = data[i - 1],                    f = data[i + 1];
      const g2 = data[i + w - 1], hh = data[i + w], k = data[i + w + 1];
      const sx = (c + 2 * f + k) - (a + 2 * d + g2);
      const sy = (g2 + 2 * hh + k) - (a + 2 * b + c);
      gx[i] = sx; gy[i] = sy; mag[i] = Math.hypot(sx, sy);
    }
  }
  return { mag, gx, gy, width: w, height: h };
}

/**
 * Separable box blur on a float plane.
 * @param {{data: Float32Array, width: number, height: number}} plane
 * @param {number} radius
 */
function boxBlur(plane, radius) {
  const { data, width: w, height: h } = plane;
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  const win = 2 * radius + 1;
  for (let y = 0; y < h; y++) {
    let acc = 0;
    for (let x = -radius; x <= radius; x++) acc += data[y * w + Math.min(Math.max(x, 0), w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = acc / win;
      const add = Math.min(x + radius + 1, w - 1), del = Math.max(x - radius, 0);
      acc += data[y * w + add] - data[y * w + del];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -radius; y <= radius; y++) acc += tmp[Math.min(Math.max(y, 0), h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / win;
      const add = Math.min(y + radius + 1, h - 1), del = Math.max(y - radius, 0);
      acc += tmp[add * w + x] - tmp[del * w + x];
    }
  }
  return { data: out, width: w, height: h };
}

/**
 * Otsu threshold over a float plane (values expected 0-255).
 * @param {Float32Array} data
 * @returns {number} threshold
 */
function otsuThreshold(data) {
  const hist = new Float64Array(256);
  for (let i = 0; i < data.length; i++) hist[Math.min(255, Math.max(0, data[i] | 0))]++;
  const total = data.length;
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0, wB = 0, maxVar = -1, thresh = 127;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB, mF = (sum - sumB) / wF;
    const v = wB * wF * (mB - mF) * (mB - mF);
    if (v > maxVar) { maxVar = v; thresh = t; }
  }
  return thresh;
}

/**
 * Draw a RawImage into an existing 2D canvas context (browser helper).
 * @param {RawImage} img
 * @param {CanvasRenderingContext2D|OffscreenCanvasRenderingContext2D} ctx
 */
function putToCanvas(img, ctx) {
  const id = new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
  ctx.canvas.width = img.width; ctx.canvas.height = img.height;
  ctx.putImageData(id, 0, 0);
}


const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

/** Numerically stable softmax. */
function softmax(logits, temperature = 1) {
  const out = new Float32Array(logits.length);
  let max = -Infinity;
  for (const v of logits) max = Math.max(max, v);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { out[i] = Math.exp((logits[i] - max) / temperature); sum += out[i]; }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/**
 * Closed-set food classifier wrapping a fine-tuned image-classification ONNX
 * model (Swin-Base fine-tuned on Food-101 by default, 92.1% top-1).
 *
 * Isomorphic: pass the `onnxruntime-web` or `onnxruntime-node` module as `ort`.
 */
class SwinFoodClassifier {
  /** @private */
  constructor(ort, session, labels, opts) {
    this.ort = ort;
    this.session = session;
    /** @type {string[]} raw model labels, index-aligned with logits */
    this.labels = labels;
    this.inputSize = opts.inputSize ?? 224;
    /** Calibration temperature (fitted on held-out data; 1 = uncalibrated). */
    this.temperature = opts.temperature ?? 1;
  }

  /**
   * @param {object} ort  onnxruntime module (web or node)
   * @param {string|Uint8Array} model  URL/path or bytes of the ONNX model
   * @param {string[]} labels  index-aligned class labels
   * @param {{inputSize?: number, temperature?: number, sessionOptions?: object}} [opts]
   */
  static async load(ort, model, labels, opts = {}) {
    const session = await ort.InferenceSession.create(model, opts.sessionOptions);
    return new SwinFoodClassifier(ort, session, labels, opts);
  }

  /**
   * Classify a RawImage.
   * @param {{data:Uint8ClampedArray,width:number,height:number}} img
   * @returns {Promise<{probs: Float32Array, top: {label:string, index:number, prob:number}[]}>}
   */
  async classify(img) {
    const resized = resizeBicubic(img, this.inputSize, this.inputSize);
    const t = toTensor(resized, { mean: IMAGENET_MEAN, std: IMAGENET_STD });
    const input = new this.ort.Tensor('float32', t.data, t.dims);
    const out = await this.session.run({ pixel_values: input });
    const logits = out.logits.data;
    const probs = softmax(logits, this.temperature);
    const top = [...probs.keys()]
      .sort((a, b) => probs[b] - probs[a])
      .slice(0, 10)
      .map((i) => ({ label: this.labels[i], index: i, prob: probs[i] }));
    return { probs, top, vector:Array.from(logits) };
  }

  async dispose() { await this.session.release?.(); }
}

const labels=["apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare", "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito", "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake", "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla", "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros", "clam_chowder", "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame", "cup_cakes", "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict", "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras", "french_fries", "french_onion_soup", "french_toast", "fried_calamari", "fried_rice", "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad", "grilled_cheese_sandwich", "grilled_salmon", "guacamole", "gyoza", "hamburger", "hot_and_sour_soup", "hot_dog", "huevos_rancheros", "hummus", "ice_cream", "lasagna", "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese", "macarons", "miso_soup", "mussels", "nachos", "omelette", "onion_rings", "oysters", "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck", "pho", "pizza", "pork_chop", "poutine", "prime_rib", "pulled_pork_sandwich", "ramen", "ravioli", "red_velvet_cake", "risotto", "samosa", "sashimi", "scallops", "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese", "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake", "sushi", "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles"];
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
let classifier;
self.onmessage=async({data})=>{
 try{
 if(!classifier){
 const bytes=new Uint8Array(93297500);
 for(let i=0;i<5;i++){
 const response=await fetch('./swin-0'+i);
 if(!response.ok)throw Error('Modellfil '+i+' saknas');
 bytes.set(new Uint8Array(await response.arrayBuffer()),i*20000000);
 }
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
 if(digest!=='e4ee9f777bd3c25c73e4822cd5a3f0442bf6f74bb7da2a301b4d0056208704e4')throw Error('Kontroll av modell misslyckades');
 classifier=await SwinFoodClassifier.load(ort,bytes,labels,{sessionOptions:{executionProviders:['wasm']}});
 }
 const {top,vector}=await classifier.classify(data);
 postMessage({top,vector});
 }catch(e){postMessage({error:String(e)})}
};
