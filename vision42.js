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
    return { probs, top, vector:Array.from(logits), features:out["/swin/Flatten_output_0"].data };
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
 // Expose the pooled features of the existing verified model as an additional ONNX output.
 const at=92732148,modified=new Uint8Array(bytes.length+53);
 modified.set(bytes.subarray(0,at));modified[25]=207;
 modified.set('62330a162f7377696e2f466c617474656e5f6f75747075745f3012190a17080112130a0c120a62617463685f73697a650a03088008'.match(/../g).map(x=>parseInt(x,16)),at);
 modified.set(bytes.subarray(at),at+53);
 classifier=await SwinFoodClassifier.load(ort,modified,labels,{sessionOptions:{executionProviders:['wasm']}});
 }
 const {top,vector,features}=await classifier.classify(data);
 const centered=features.map((x,i)=>x-mean[i]);
 const scale=Math.max(...centered.map(Math.abs));const profile=Array.from(centered,x=>Math.round(x*127/Math.max(0.001,scale)));
 const scores={};
 for(const [id,ref] of refs){
 let dot=0,xx=0,yy=0;
 for(let j=0;j<1024;j++){dot+=centered[j]*ref[j];xx+=centered[j]**2;yy+=ref[j]**2}
 scores[id]=Math.max(scores[id]||0,dot/Math.sqrt(xx*yy))
 }
 postMessage({top,vector,profile,extra:Object.entries(scores).sort((a,b)=>b[1]-a[1]).slice(0,2)});
 }catch(e){postMessage({error:String(e)})}
};

const mean=[1.23247, 0.88568, -0.17988, 0.99483, -0.06782, 0.49212, -0.20265, 0.77675, -0.80331, 0.6468, 0.00915, 0.83978, -0.08019, 0.51138, -0.02694, 1.02149, 0.31593, 1.06663, 0.47669, 1.39071, -1.15457, -0.09615, -0.00786, -1.92957, -0.27673, 0.58683, 0.58881, -0.98679, 0.09083, 0.53098, 1.39946, 0.59113, 0.33046, 0.04852, 0.03087, -0.77116, 0.20598, -0.17427, -0.6314, 0.10914, 0.23601, 0.50653, -0.8141, 0.09518, -1.1512, -0.53892, 0.55022, -0.86887, 0.74486, -0.84989, -0.80527, 0.66418, -0.22512, 0.33885, 0.18792, -0.68523, 0.30632, 0.40535, -0.20331, 0.96688, -0.65901, 0.85537, -0.11561, -0.27706, -0.8035, 0.04396, -0.50982, 0.57849, -1.52004, -0.6303, -0.66725, 0.13089, 0.47408, -0.43048, -0.51077, 1.43896, -0.20355, 0.80087, 0.04271, 0.10414, -0.26502, -0.16889, -0.8943, -1.04987, -0.54373, 0.72205, 0.94894, -0.57169, 0.17174, 0.16642, -0.57041, -0.34106, 0.29784, -1.02363, -0.75852, -0.28451, -0.22235, -0.9434, 0.68628, -0.09897, 0.76913, 0.0897, 0.71312, 0.83376, 0.61985, 0.39728, 0.82036, -0.11212, 0.27371, 0.46312, -0.01833, 0.21861, 0.205, -0.73665, 1.15711, 0.89346, 0.34648, 0.02552, -0.06246, 0.53779, 1.1449, 0.82393, -0.22149, 0.99547, 0.024, -1.35418, -0.65001, -0.64724, 0.77813, 0.9941, -0.81062, 0.69298, -1.04264, -0.49301, 0.20823, -1.0317, -0.07992, 0.30483, -0.38955, 0.69857, 0.44974, -0.17251, 0.52652, -0.25768, -0.56784, 0.46957, 0.49615, -0.08008, 0.14163, -0.38972, 0.09199, -0.20238, -0.82439, 0.03678, 0.29553, 0.52687, 0.31937, -0.44727, 0.55438, -0.27926, -0.15077, 0.08782, -0.33128, 0.45358, -0.15456, 0.3891, -0.16291, -0.30568, 0.2482, 0.81918, 0.72015, -1.7212, -1.18573, 0.76687, -0.15933, 0.83791, 0.71702, 0.08482, 0.15629, 0.18644, 1.28958, -0.45373, 0.44607, 0.15611, 0.56694, 0.42441, -0.65446, 0.53127, -0.88268, -0.87254, -0.63715, 0.01564, -0.56823, 0.72798, 0.45808, 0.08934, 0.33362, -0.36141, 0.41594, 0.19157, 0.2184, -0.04308, -0.2303, 0.20884, -1.30503, -1.23235, -0.60445, -0.60938, 0.05768, 0.54343, -0.63485, -0.90362, -0.61287, 0.20041, -0.84211, 0.66224, 0.06447, -0.78691, -0.52819, -0.04483, -0.93988, 0.98977, -0.84556, -0.39149, -0.38198, 0.71449, -0.31296, 0.02945, 0.01166, -0.07404, -0.03307, -0.51931, -0.49034, 0.34838, -0.16226, -0.41035, 1.27118, 0.37893, -0.64152, -0.27011, -0.49579, 0.07852, 0.79753, -0.20063, 0.34439, 0.60466, -0.43998, 0.40977, -0.21151, 0.5917, -0.97443, 0.56303, 0.27766, 0.65497, 0.00058, 0.13462, 0.86, 0.09733, -0.91335, -0.21747, 0.61147, -0.743, -0.44364, -0.24818, -0.22156, -0.50109, -0.45231, 0.27594, -0.49045, 0.68126, -0.56604, -0.52336, 0.2061, 0.21509, 0.1324, 0.50748, 0.00277, 0.25572, -0.59502, -0.2443, -1.1066, 0.80756, 0.49935, -0.03489, 0.03232, -0.26178, 0.88209, -0.0418, -0.76601, 0.9003, 1.1699, -0.60031, -0.17478, 0.52431, 0.07236, -0.67566, 0.30863, 0.13893, 0.06794, -0.15673, -0.26365, 0.75924, 0.55409, 1.20173, 1.13138, -0.17603, -0.05261, 0.44513, -0.05558, -0.36394, -0.10512, 0.27118, -0.31037, 0.74324, -1.49659, 0.18399, 0.19038, -0.37758, -0.16891, 0.22616, -0.17706, -0.165, 1.12142, 0.93988, -1.01105, 0.99216, -0.43569, 0.33625, -0.92596, -0.20039, -0.02235, 0.21834, 0.18737, -0.45208, 0.0743, -0.5523, -0.48747, -0.19582, -0.23319, 0.22838, -1.83844, -0.25194, -0.21656, 0.54138, 0.40497, -0.06289, 0.00017, 0.31676, 0.12142, -0.6034, 0.37278, -0.32087, -0.33288, -0.64266, 0.29899, -0.88933, -0.11861, -1.85618, -0.18071, 0.88728, -0.77255, 0.10987, 0.51103, -0.74468, -0.51788, -0.2575, 0.12493, 0.115, 0.04219, -0.48502, 1.39777, 0.53724, -0.23418, 0.37271, -0.55425, -0.69047, 0.76423, 1.72599, -0.52414, -1.63438, -0.22063, 0.75233, 0.40167, 0.11891, 0.62192, 0.89652, -0.10699, 0.06884, 0.13996, -0.3418, 1.22798, 0.32675, 0.17845, -0.84663, -0.46377, -1.51699, 0.79401, -0.81852, -0.01608, 1.32274, 0.88781, -0.64959, -0.37247, 1.35034, 0.27151, -0.84856, -1.14172, 0.19817, -0.36049, 1.12834, 0.91546, 0.57921, 1.13514, -0.47005, 0.03755, 0.07183, 0.05316, -0.60474, 0.80852, 0.73553, -1.04526, -1.14204, 0.26637, 0.18678, -0.77205, -0.01005, -0.45992, -1.76961, -0.23292, 0.06012, -0.42604, -0.1027, -0.31027, -0.38143, 0.56546, -0.01994, -0.22857, -0.02914, 0.16616, -0.70699, 0.71554, 0.25102, -0.83578, -0.97799, 0.74974, -0.23907, -0.41849, 0.64081, 0.04176, 0.50401, 0.93993, 0.68316, 0.41976, -1.58882, 0.0129, 0.41641, 0.77432, -1.20892, -0.34056, -0.20586, 0.08745, 0.85193, 0.15666, -0.35513, -0.45821, -1.20296, -0.32624, -0.41954, -0.2362, -0.1139, 0.25467, -0.3302, -0.33955, -0.08967, 0.71814, -0.52535, -1.45455, 0.07441, 0.19503, 0.39554, -0.06328, 0.1299, -0.13222, -0.03984, 0.28215, -0.94626, 0.24842, 1.05289, 0.08956, -0.12961, 0.36612, -0.67539, -0.69878, -0.39081, -0.36497, 0.12954, 0.43835, -0.30492, 0.62608, 0.62551, -0.96768, -0.04623, 0.48453, -0.28265, -0.16654, 0.22638, 0.04459, 0.01348, -0.32378, 0.34188, -0.88226, -0.518, -1.06528, -0.33889, 0.43459, -1.0357, 0.29978, 0.41831, 0.18928, -0.97795, -0.90908, -0.30131, 0.22612, -0.11319, 0.25678, -0.18809, -0.24139, 0.515, 0.21201, -0.57914, -0.31213, -1.06528, -0.83585, 0.86966, 0.42774, 0.23826, 0.20289, -0.10802, 1.46594, 0.28782, 0.49114, -0.10843, -0.4232, 0.13578, 0.36079, -0.3025, -0.66932, 1.07443, -0.7272, 0.12749, -0.70138, 0.5929, 0.93951, -0.20871, -0.25544, 1.07522, 0.17038, -1.27805, -0.52587, -0.31642, 0.23871, 0.49169, -0.3135, 0.14978, 0.87733, -0.3413, -0.38227, -0.3606, 0.40439, 0.04518, 0.12119, 1.05464, -0.40783, 0.71656, -0.82869, 0.42887, 0.40266, -0.47226, 1.27117, 0.40708, 0.07239, 1.49071, 0.28187, -0.07994, 1.20832, -0.7447, -0.34593, -0.60544, 0.72217, -0.47792, -0.24697, 0.84921, 0.17406, -1.41017, -0.53106, 1.12322, -0.12761, 0.3291, 0.40814, 0.88462, -0.87799, -0.14763, 0.13863, 0.0638, -0.03602, 0.29304, 0.07513, -0.13548, 0.30575, -1.21258, 0.05082, 0.63246, 0.67998, 0.61103, 0.20404, -0.96972, 0.40547, -0.20754, -0.25139, 0.59367, 0.64215, -0.7267, -0.19886, -0.22704, -0.72035, -0.10525, 0.99155, 1.40346, -1.42611, 0.49797, -0.36851, 0.07093, 0.23859, 0.64039, 1.55553, -0.21868, 0.35619, 0.20596, 0.54204, -0.10984, -0.54043, 0.09224, 0.86942, -0.27309, 0.64798, -0.95953, 0.17586, -0.18223, -0.06881, -0.46568, 0.02533, -0.16367, -0.57466, -0.65913, -0.35777, -0.16517, -0.18332, 0.69773, -0.60117, 0.81623, 0.24215, 0.17058, -0.38159, 0.17145, -0.07732, 0.7248, -1.09608, -0.64046, -1.24885, 0.28838, -0.20081, 1.17431, -0.09374, -0.60439, 0.08362, 0.08169, 0.66066, -0.45787, 0.12797, 0.0128, -0.50567, 0.23034, 0.07503, -0.68073, -0.45384, -1.3535, -0.32681, 0.22021, -0.14735, 0.0949, -0.7113, -0.4916, 0.11742, 0.49808, -0.93924, -0.14217, -0.40993, -0.63332, -1.97284, -0.59708, 1.33581, 0.21235, -0.25332, 0.72255, -0.52049, -0.68504, -0.93611, 0.65276, -0.2506, -0.0349, 0.33916, 1.02964, -0.60454, 1.06424, -0.78397, 0.45989, 0.14167, 0.1893, -0.77257, 0.77384, -0.18181, 0.06596, -0.57841, 0.12827, -1.1263, -0.58299, 0.5602, 0.79305, -0.36335, 0.56419, -0.65779, 0.63977, -0.08418, -1.81794, 1.02978, -0.66426, -0.36846, 0.50642, 0.48578, 0.01675, -1.18259, -0.67911, -0.82984, 0.28846, -0.93281, 0.74191, 0.41213, 0.31872, -0.02035, 0.8842, 0.88432, -0.47427, -0.03414, 1.24656, -0.19881, 0.29267, -0.33344, 0.17165, -0.89281, -0.51766, -0.10023, 0.14236, -0.20277, -0.4507, -0.82125, 0.11973, -1.29939, 0.65765, -0.21954, -0.46798, -0.40113, 0.34324, -1.08932, -0.40167, -0.27277, 0.19938, -0.65116, 0.84216, -0.83492, -0.15582, 0.52586, 0.47243, 0.35704, 0.14414, 0.23403, -0.12565, -0.28502, -0.62306, 0.60353, -0.60997, 0.02014, -0.01267, 1.37339, 0.45693, 0.14037, 0.81805, -0.61357, -0.08232, 0.50574, -0.13036, 0.37204, 0.07907, -0.96948, -0.38974, 0.33298, 0.47049, -0.725, 0.59369, 1.21292, 0.7137, 0.80426, -0.02561, 0.12063, -0.816, 0.99348, -0.27509, -0.43071, -0.34054, 1.28805, -0.85299, -0.87283, 0.78335, -1.16195, -0.11862, -0.51409, -0.40228, 0.31692, 0.33356, 0.38767, -0.138, -1.19406, -0.0484, 0.83224, -0.10551, 0.18705, 0.13407, 0.44825, -0.06834, -0.04866, -0.34216, -0.20091, 0.29451, -1.70965, -0.80891, 0.78917, -0.7021, 0.17126, 0.00181, 0.94644, -0.50039, -0.27527, -0.34383, -0.17294, 0.15758, 0.24164, 1.13938, -0.51566, -0.64494, -0.77805, 0.39992, 0.35842, -1.01285, 0.37978, 1.00008, 0.26443, 0.04493, -0.59958, -0.11812, -0.4837, -0.60031, -0.39802, -0.47462, -0.91158, -0.42353, -0.889, -0.87538, 0.08989, 0.46994, 0.64898, -0.28903, -0.77269, -0.30861, 0.83062, -1.27743, -1.14424, -1.26668, -0.16425, 0.46277, 0.40141, 0.60302, 0.36427, 0.25484, -0.96801, 0.28675, -0.6468, 0.84653, 0.97737, 0.20791, -0.29986, 1.17886, 0.31164, -0.92049, 0.81638, -0.04738, -0.23148, 0.32737, -0.68227, -0.05811, 0.03519, 0.03328, 0.88613, -0.78552, 0.55171, -0.58339, -0.11442, -0.5202, 0.07457, 0.4127, -0.17708, 0.29193, -0.40957, 0.00766, 0.64596, -0.22573, 0.44725, -0.00743, -0.2397, -0.29918, -0.91819, -0.85721, 1.14075, -0.74712, -0.58572, -0.8362, -0.64424, 0.93641, -0.39304, 1.18609, 0.60491, -0.56861, -0.00221, 0.91293, -0.09182, -0.05791, -0.48551, 0.27117, -0.72802, 0.78415, 0.10263, 0.72559, -1.06897, 0.40506, -0.45442, 1.04113, 0.02355, 0.33236, 1.19664, 0.22463, -0.27795, 0.29839, -0.51258, 0.19606, -1.06989, 0.03207, 0.10584, 0.76286, 0.95796, -0.16804, 0.76573, -0.09789, -0.23629, 0.94783, 0.07245, -0.07479, -0.2793, -0.02245, -0.14526, 0.23565, 0.2889, -0.61181, -0.88795, -0.07506, 0.5649, 0.57242, -0.24866, -0.46084, 0.94663, -0.05266, 0.14466, -1.78468, -0.08075, 0.68316, -0.77492, 0.03582, 0.23299, -0.12027, -0.11144, -0.39559, -0.43969, 1.11109, -0.28821, 0.37108, -1.02851, 0.43605, 0.30681, -0.41464, 0.94797, -0.55785, -0.86854, -0.53936, 0.38294, -0.44922, 0.65125, -0.77333, -0.10041, 0.28661, -1.1973, 0.06028, 0.5228, 0.69955, -0.02926, -0.72324, 0.19356, -0.37653];
const refs=[["avocado", "6+8D9PvDIBsL3rDpGg3tLOsd4DI8VNctue26dePqBunAECI3O//nBecRPkDeCcQVxkU1w8wXvDIgMRHnCg7wFb/2Gc1j2k3HzR8RFCHxKrYdOhg9pB/R+RAyCMPnF/fz3wENxs7vN/T17KMSM+JB3OEI9SMH9dHz0ekQ8bn5yhIp2xL/DTP90wDsEBUBAyMNA+ov4vubUSwWHbcC+Qjo9AsGBhOj5uRIFAXSIBwSHPHU4x4LXRdQGPU91086yAANMwfBChTr/Qcp58P+8xkCue3vzyoDyPol+K8a/zAVMkP1t+BV+/Wm0Myl6d74vbwc6PUTAwoo4wj150c14A8DP+4Cyv+y7/kE+l0hGJ/9IDcDSe1Q4f0EE+AqXc79DSQjI1uYI+fyKvMGKx8h3BQIpvPAAv8A0BkSzdnHrvsKKEeq7Mf1P/bk+BoKFs4ah/jcKBICvCj1Agn079XfBeL6wg8Q7vr30ufsxhQAPh/Y4CP9J/8O2sv36O4XD/0L/wIq+SCj+RPa0/n7D/jvMx4h4b4BASQePgfzBgTl1+IDIOHlQ/k0QQ4LhC4RJx2y0hVIPjwTyOjq2w8S7Tod0y3+7dCq4DAkKwQsDAHP3QB/F/K1GOUcBvIHq/c7/v8F+iokNx3aC7U1GgPsDuXSADMZvx74RCo2Fg8cBvTVwfrLJfsH++oZJgZC6RLO9kUV0goF60UKMwYfHK4yx/fDGOLt6cQuL9wW+Drs9oZMCgPe5i0a/MPj56gTAPPnNc/pDCj6JujTKusC8QIr2h7umRcK7+4F4APsMc8wIS065wY0CjQaGSVP71X8NOHt6e8EASQ27Ryz1hMv23zWOMA63Obqzl891P/43RzbOgD+6CU+BwgP1ALtARdd6eH3oioKEVAL+O4TN/ILn9f19yD0NgnjJCHkzRD0xfm19mIkFs4hO+Hh+yno4QDSCSbEAfi2UdHWzez7RywvvvT9LzMX/yvt50IUOu7tRubUCAAcMLDVUxYb4eIeDBH2FxLuF/8t6PMi3zv0tHvmLR/+HBjf/QrOXuUeAtXgC93p+Pu4/BX3zuAr4znAySQN/fVA1yegCiD9DS773ygGBg7bAvkD2MgtN8DuEPzKDtk02r0hIvA+AsX7CRD9LTfJ5hsQ7yTY5gntG60/F+Mb7AQqzTMh8LPw3gUM/kMI7uEGBu4f4QoC9ur77TwXSv0bqSbuafE2Gh0F9g/W/u/IK7oW6gj4A9ykECRW9/sq2yba2zIyGgftcRz9CgrQ0/8u3hdZ5JYDEtpg+AUOJAoE9VLkqhbM5s0KAuUtPxMZ0P7pNP4IEOIC8vQTBzHe1+US97nD6RT4CshG9ug37x0nGzAY7sAF/wgh/g=="], ["avocado", "4eoABsvKJCUq88PmPT7wA+kh8R4m8+I+/QXk+/kNEgSe/wfI+QPUNARE/iroWQHw6gIlgb39HQAJ+BsCBOjzChwQAgEW50EC8BYXCQzUOfkL2Bz1vPnl5g8IC/z596cKFv4AwvbiCQAS7zvcHcjrxAjt5BbrOefi99Mm0A7Z/QUq3fQcC/UMzjke5OQb9hYMBwn0+duyPDwO9/QVJTUb5kr94cC0+/o19gnP9foBHd8l2ikJDOsqBxFN+xEiwcsXD+DO1Brx3/ntBuoB4RnJ58UOJAsuAeAcMPM5Cw3dGQ652dYaBtbP3fr3GM3t7fQmG9Md3j5HGSYX3yAfvkeYKAvvAejh5/b+KPoA+7/VAO8E/u4u/AQl+Qb7FJwhACkLUDQDODnIB/3vCObpDwD51xANvcK65gru+/eev9wP5kDFKhMOJgbZ/xLvIso42v74RvEPwuUI0ePt9ubqAvHr9NnvxxDO0RMY1xkiPfMGHv8yViwPsAHasQkdHtn4/yEK9Cbk8/P+1+Lv0dn6Nvjj0/IhEi/5G//PJs3G8EX1D/PN7CgNBQoM/hT5/gWu2SXhC2r4/wJrDDgf5TLe3P6++vfP8+AAR8QoICnEGcpQBQLe8PjgPUPzlPsZGxQH1vz/DvHuDuZe//vqKeri6VYa4hcSDUQEMR03QPTv0gidIdEJ/AU6TwMCK83C0wT9+xALFkcDWPg6JB1E0/sJMe4XQPAP4NyqMA73Bggr8uTM5hEw5/sP+d8qSPb0M9HB5zDqGe/KBP/d6D3uBgPh1EYkCgUiAdACIgYyCsQ91wU5Oy87wOMGEcY9NREJ7uMIKBHfstbc2scq/lfr2wcC4erT0isC4v0k4D68+8jtADP49cgk2brYLQJxHxgtxAH0WDHiCQAuL/oq58f1rs39NzII5d8s1ssQLfm9AC/GIQYpGC/I2v/7+AQBJjL8Q+gPI7TiEBPSEjUlvTTq9R8uCya68nIVIf7qEfoQPUch+NQyICwAKP8aGDME1vHzIy0M+ewg6v0S7y7d+fbw2jH48tEdE+UP3OAHT9/3tMMN/j8E1AT3KjPd1f34CfI22Czo9ADNKtcSAurkJeoA4uYU1+EHN8gM/s3FAMQn6/jzF94hI/gA/xX34geu20ULBiTI/xsJCeJiHOnyAz7/wPzzBfnw7N3sSdPF9cMDGiQ8/dsMvOTb80n5TSZE/wkVdckk3g794NmpR/zYL+8u3BoiC//f9Q0w5LpJ7y/3Exg7Qf7oVC0BJQP2/ecZuhABAO8WWfH189oT7fTw8yzW+yLB8xU89CXvPfL1HTIVDtcp9vIlBxAWBuey5O+vJC38/0UUK8jcD7/0Lt5HNyMMG8EDEuQGFw=="], ["avocado", "0h0Aqi/KKyg5zfn6JeILGfAs2KQl5e0Zy/QEPyY36PAC/v8LCw4mDdre4SQv48lFvCkyAs4TzQAQFjER+gzo/C7s9gQqCSoXFAhETCHh8LUADO4z0BcYzhoM9fIm4v0CChT6z/oe+yDd6eUcIfAI5/AaDTQWGuAiBOPrJDYNBAAxOCHnAxT87PLfRuzuIvEJGfg/xgXsOwst8djZvRkW9AT71tHrOO0DJ+6zBSQS7ATR6gbtVRsOIgot7/IC8wn7+NPO3Sn11xkmucve1P7+tx4c7H/pve/z9Ocg3xssCznj98wX5A+3zezt9vQSyN7v7QxI2tfm8RwN7A79FyHXLukfH/Xm6wf/7TUh/+sxEOYMHPEG6QLeDuf6Hts8GL4fMyr2Kw8V6d3Kwyf2IFjn7Oii4jkYwP3dEAG/6VAqAhHqDg/oERoHui9H+/8r+Fcc/+UpAO324tD2QPEnCxDr28D24QsMBRjf99wfEefs4iokGRceDCza7NTz9wgUKBfOGuwJ9cT7GxgV1MoFCvMN+Pwg/iwv5hfw2z8M0ek3OgPXEw0kJQkR8/cS8vriBf/J/yLzDP9I3OYN6h4d1RkNDezX2h0a+TQfGhGtFdsFPz7p+Q/m+fAY1sfwPiHu2/EB2gH7CwnyKTTcIOwaBx4Q3zPMuxAI6/QBEPIC8vHWIfvf/Bj1CscK+QoV7xQWAQceGzc7F/LcGdoR2SsFyQgYFd8EIuri1UIWMAfbLwT49PXj8c3m7+cA9gUIFYsF7wIbEejy+gDTCJUlz+Do5fzoyAoPyBT3GAAp4trsLepB+wU7FQNVCx8XEDb/+ALPvem79x7+DA3nD2zf6wLmN7gF2/UsxgIEG/zf/vD4y/j7EzrrDCjJAB0i8dgL4fAy2yX6PRv88v4ryRX7C/XGB/8qKCn+1ARJrPbcCQce/tQx6O7x/AkC+QTvHeXdGCYSCwfU/egdHNDc1hPi9Rjf8Ooo0vjhHfziNAAWKvfx8/vq5eoZCdwaIh9rAy/7Cf3x1RIiHgkZBjXT8hsM3/zv3O0DOv8RBOMAoRPuEOrZCBUE3RoO+yK9+gsoIdka3Qi8LRjzC/Mc9j7vASIbDegUEO2y3AMVFTkd9ArWz/US9AwmEhsT9iGrIukGK/zOASH7O/sQAtEz0dwdzyIr7AnRJdknIesIxiX+ziTi1u0p6gfk/+0F9h8XC/AtMCr5GAcJJxzr1VPK6/LvFbYHBegmLOvABAxX5f821h/tBPACMwYz7v//NDLuBdMe/sf/JOn+I+hD/MIRIOsG5Q3ZxfrWFR0P8RUsFPIq580g/Az9KPLi2QjyJwez1fDQCfIO28DuHOANINUavABGGsYD0twl+OAW9g=="], ["avocado", "KNL/BAy5wjcqRuz3gVwl+eA0AK/92gFs6E1NGtUyBBwTDP7f77w4MiH3wxwOEPY1tAbC9BgQNxo4994iMN0NBzUT9uzJEPTuByXuOQ8Dzwns0EAN0A8bxyvxJSQEAeflTe8Y26c3ygfwOxjMWgsU6k1S7hEh+Obi+vIOPtwrCfUK2xQI8A+4ER/7BtBqBAMVEjQY3yEIOdbtFN4IKtvhEuMY79brKOH7PO21Nd/CALoos1QZRlcIE8stUAf0+vyn+9YH/g8xywjBGSIk8/3bAecYAyTi8c7KESTqA+vtTyLVKR79xPgWzO7wYEPd4/Mf2f8C/R0ZF+v13wMpAPYI4+Mp7s/26d7hsRwcABgY5fA/ABjfK/IKGzkAFQYXMeLzxBHpKc44/6oZCEXmAy8b1vT6HhoP+/7mEeT3H/EV8iPwyeTTvs0OJhjg6+MoGg8T8Mkgxpw8QP0M9shXzRsOwsQV8wL37Qj4AbwJQSPi+/EDCCglHBHF9vmy7vX67e3nz8wRB6UVMAG/Ars8JQ7pDto22Pn6KCwNyuDN2wAcIhviVfi4Ne4VIT4gGfEM9hzk/rTOJfY//L/P+QpdFe/+B/oh5eIxRhcaGyXfF+/m0gTU1PXNR9YJ7jsEHQMepvEEFff4OyMOuQUNKiHbJRLDNPUL1AsUDCf//Btc/f2oPMAB79MR9djd/AmUFd0kAB797SgZFPn/4PvBC+g87N/7A//YKevr8cyx4UEk7j/+7kEKzwjgGdHpyQoT9dj1pOj8yeLh+jHr7NfaIf81y+DTA9j+Auie/M7rVrjMABTwzQvoFMIRHv7j/uwoyC7A2ywv8/Td8erYRRa9KRwx590I2wsrBewUQSwG/yIM8x340jj8+cUA6j0XEQwY/Mzohe3zDO3/HAUeXR3kFglPEmPLE/3GG9s3IgLc+OYjH+Pt+wjlIQTb7gP0Kg7t6frAChyU8+nUDinwnhzDmfrQujUOCu+87dYvBOQF3hUwEiPzVwO/GcHiBMXdGurR5v3QzDs8xuT4+EjhOR7P/foAUdkB4u8KGA7f9Bf7Ee3b8QgiOQEm9/wNHMoGGj786TMLKg357gG76RH98kj2FudF8DwhCR4m+NzgJPj31bMt7ec6NDvm+QDwKWQ9CTQfAA7A3AIRE9gNEO7OPfT7uxCy9a4TTxoEGuZPNqYJB8H30vMR47X39QDj880v7ez+6QnlEwzm/dQ23OXn+g087R9O5xgTDuFCAf0rvD8fFBEjOTAHDObwIPYA/wcG7O4ZMtruGMYuFvQbLCALPwgG50vQ7wAG/RQRFUzeMeAv6gcA+PUrENv3JL7oGioDyjguAPrj0vXeExLDQAAGMg7VUfgYAQoGMg=="], ["avocado", "BQkB5xfkA+viH+IbKgrrBPDU+/4KDvgfBP8MGPcE1/0kIjW7HQ0IECX8B+MBYOv06N4HBQoU5ADqFhfBJNn8HQjOD/Fg8/41EA/66AIiD9ISTS4IEz8W+B8sAQMVDTESBBTzHdclJuEoN+Ye2Sj/JgIKKjIE7A9C7O/p4SsFCRELuNQCQvz+AfHwGinq/dgBFvwlK+j90Q0N6e3oFRvfIQtR3x5C9AtJDQpYFhH4ETUKzADg1gX9CDjaDAEuEzcG+gnaAfAf5LbJ/uz4BR/+HgMZ2P/0Agr6CQMkDjr7++8EHFPu7BUa9RXl4eLh8wT1xObpE7bd9+zu6ULwAwHxCt/UEgcXE/0QWFwL6Cjp6QPn4S0W5tHg/SQU5CoIDdvdLPkUDN3K2Pcs7vMfxsIv9tUW5Qjg7hQDOfwLHwna3vD0HagyFwAlxv3z/ALt1SAYBf/r3BLwKu8EASfy3cr7ExUb4+kcD+TdECQp8/bu+hLaBB7gI+7MGPwlB9jr1OQW6xgN4CcD9f0BsDElzBgn593t+dkdC+wLKP8XEhP09fQaJCcWC/EkPzLe9dMfDxFBBCjn+kgCCQ7xLgQM88wKCwoX7xIMRQD45z4L4wwnICbjAjgHDNT2HOfdDuE6NBTdAeLwGPb46RUCDB8nLiMOyAr97/wQ6QnjJxT81/3gNSjeBdLfCQUBxf0VBhlGCNPQ2hsr7AbOJzT0+tnE+QH2MLrNSePst9gdARcbwwj5/i3lGiPc7hjuIPW/JB/78O7q5ggE+uy088zzqgMnpRz4MfCz+cAIIcT/FATPFN4DEM8MBePS9/D+zRICI/HR1hzUCvDx7zf+BxPu0w8eB/8A7+sBzSjoD78MyrA99Qk1BPjS6tr+6NofG+7LMRwOwvkYzBLoAP7n3/kF/DsMBxPn4sXoADf9+xfe7yRJBgs4BtkNCxf3ECgK9Bb0D88CDezm4Q0R7hPZz/MuIyznFU/jBt0T+AfpLeYY8/r55Qvy/dr85SDvMxcG5uUtTw73JxTv5ET5HTT+SRgIaQ0QGen8BOMTEB767+/iEAwR5QsnH9vl7+gbIRseB/HcCSHc+gg+BRj9PBQIDPH1A9v09yfpTRT7Gv7QEuPU9/kr+9fy2BXh5iTg3j3e7hYMDOHyOhDqKP7R3Qf/HzPs6xX7+sqt3wUXCxEk//2p0svm7xnBJsvx7gb1DRnxHRo0A+IVgQY4JksRCf4EA/3p8c0B+/Ph7/7c/hSf7g6jGfz8LB0O6Q4V394R8DP+4Snx5RUJ783zD+MONw0Y5tkg7CT90A8N+gbqDxA58us+7BTXH+L84NXso8bjB/AWz+LsGvrr7PYt9+bl2i0RMfg/0e737vP11w=="], ["friedPlantain", "IBz+B+ISMhMa4Q7JJ976Q/rUyyQAGAm4KP/iBeikCvn6/PwMCc836N8S/8rmzgE73Oj9PtsM8CPh5Aka2D3gEAQb2TwPHMTSFawPHT/mFSHcOxDjCvrpuPvdDvsKOQDtFu7+6DoT+DsG+SUR3OvrABLeLhALDh3yES0y+0Qe4v7VO+3MM7b7GPL1v+IY7CXnNR7VDgjT8ez8vxv62OQtDCf5KQUjFeO6FSkuBO0a5DzvE+sPTgcJNMjF984OJhBK+SUJ7tr0ByzMxjX3097wLxHwAhr6CTEWFf7i0+vaA+JWHeb2QAtPzRAzyuoVCg79CdDn3gjPA38ZFvX/ExscQBgeFgj5Myv49v8HBw3nABwB2+4D9UISBQQK7Afn0hstDAkBF+cAE+KgGbbUDgzgFvnE/8QgAfoMIQDaCudQAuj3zfjOIO0b0kfW7PnaSh3Q6QMwBwAblOTy7wsXNuTmE/4TKPzeHu/05tslDOtCGgnhxBww+zEVGBTqPMD+xQvOFuwOKd727zDf8wgyMtriHi/w+Afty+UJ+wUvOe8wAdoC9tYi/P0o99X2DyQA3iC/0gAL4QUI1cAh+9H2FOcA+hHY5doM1ewS4PwEDesc1/YV6zjn2hMJAs3KSQPuGLv8z/fc6QgI+QAiCb4WwfHd+vUL7Mnv7uMZ+AHwHRw15t0BJOkTEQ4Lz/EzRxrUDvQDJ7/mAhgZEwEA3PLkGusJuhbt7+X6Bgsw/OUW974aPtfdFePx0RsRyg4N9hrhN/vAJSsrBfgG/j0ZHfW3J+/oAxMH6BEQ+WDoof4ItdMIOB3BEjst5DUeCa/DNe4p1f/LDfQxCN4CDw5WDfK5HT0aZtzKBxrA5cfrChYbJtjeDA+0Fh/5+BXQ1QTvNjT9Ty4fBfjV4QTu3Mj9DOG+7cQI3AMsLC7osx5t76UBHDivFd/3EiwANABWC/jryRBO1wvOO99UtvLk9Q7lCf8jKAAk2P7g2QYqJNk/6NxHBNwI7w8P9CsF/B/66DXou8zL9dPxKd/3yc32Cx1H/Sce9zQR8D/37OUZ2wDzFfdH+ubYB/8eyUMh9QD3NpsCQQYI3AQB8zgR6xbJCcIeGW4n+agf9eEOGvYT8Ugr7+3rPDLkAPdH1vIi6AHp7d4c69krBf6x+RwWA/ku2iUX/tX3KPEUDwriJd/++x8f9vL3+OMc6/vzFBYkRiLbNB/z9QsHDUcVxvUN8jMjEP/0KfIVIM8sLOUFDPMJ7dgE6M7NDQUuxjnB3vjyA+PyIfnuIg3k3DgXAhf8AvcBP6/w3dkGRh3m/er06TDO7fgmMhkGByIU2wn42hgb2rrlK9frtRrZKdsODev6zsPP5/XpNy4X8iNEKg=="], ["friedPlantain", "Lvz/SQsHMC4VzTTs1Ncl6kLPEFz08evi+eFCFT8NCPkIIgwfGyUluez2OLosCfgL+iS9Njzy/TWkw8BGIOI9J+z/0k4mIM8ME+j6OBAVyAPcCUDaGiMB++Ha2UEi4iwXSezcMAkX+UFMINHXF+oVLju8DgMRCfL7HAcu8vsdAB8HGDUrGTMjJOwzytoa9nXZ1P8GMSfU3efX5kT8FPcDCzQEAwHl86Gv/D//BgD8/jTdJNxX7QD94+vSSe7l7/Ep6/c4GvpNGAfc1Tsh/M203gkfJNs3GRsNDuLRmCLr5bQLLArs3Pn75DQl4N73SwQYNfETLce0/iIeO54CCvFBDNr+NRhB7usDB/LJURsz58QTQMYM98wM+9ffsEoK01cSBPDCuwEZI9MnA+fj0hknM+2rGfLeLejm1fgZCt3j+Rog2c0rwdP/0cnWHhOwaBbwOhoEFasI9gpSDTM2HrQ7UCBS9MUcD/kWDwb10QUVAuzC77X9qzsYASb5DuPMx8faGRHTCCb6o3DD7Q9EDwfPAhoMwPHn/9LaIuxEAQ4cE+tnEdr668YsPhn1BB/rIgoKKM7NNBUI8839M7oYJ6oLwhMF+gEXDvMkE7vsLBMArvMT0+ft7eEoDyfPBBPo0/XF1wFE4w0I2OZtJRfe0S3dM/nlCdkh6ujpKDsi6eYg+b3SAxXu7DPnFCgUIf4T6BAu1wYIMfrrEt/29eoLBdP+AS3H0uk67qU2ADn92MsO3NYU2xZQ8gD8pQAXOwLVMhOz/hcV5Oso7BDVGen6EBTICgjrtdA602Hb3EPs1iDP6Mj7zu8h/kMc8uwBQjPe3R0N8z0lFd/Y090NMhqr2xcW6dPmCycdFa4VDeK0HLrzH/629y0FBTizJQUQEBqwGe4Z4t8YxAX5/u8TBrSr0OkC2PH2WhYHuTtTKBQXDNjJzfD1FeP5/8kZADWQ8efU4pzzHd353+FCDwQqCgEX1LUA3q8zAkvoxChUs7gxvPjK6xDM+y0S/CGp0+z5EPwDDAO7ZBvh96cMQgX4Cg3FJPADqPD33P7s6gmoEONM/Pv8AiD2E85mMLkZDBO7/wblIxgXOgLTvCM1L7HaKQbmExYwzVnJCgLezCr9/0vMcv3et/ox3PRyK+cxLQby5tc3BBAsFjfgA9/2A/MaQ8DN41QL7f/hBfU1AjcF1ybbS4FN0/4QLgYqGCfaIwYuBCE09VoNPcBW7VH//DLoHML8EL0mJf/vAfatCLL12RY55Q0Q7xax79QhFv3qPvbt9BIC5O/OHzoD8MgFDtUQ7eUPKh3S0uDM7uL4DyEFGkobDCyv8/gc//w0z7UAIcAdC7rGJjw1B/UUNdrsmQs9Rk3vBvj9tA=="], ["friedPlantain", "GBgAAwsH2vEL9zLVXkLe//vzESLpGQSrALYF8+HjEe0BDBjpAtrm+fX1Iqzey2nUAaX0HNEFAeAWyv/o4zjQEeXu7CL+E1LvAd7+3DbHCgPjG+noCuIXvyHtCOwxxEL8GAHuFhTZ5CnkRTQH1uzWGfgNQR386yQPAzD71jTwCr6/BwoBOcwG+t1EIRXrLMjd6wTsJfLaFBAwz+TwFAQ96CfcET7++AAODv8dFxItGerYBfzmCwP6ARn/1B4HICgP3yIZ9/FC9RAasA7H2P2xACzf9fMW8TIWFBgkCg4YCe8W1vP/Ut0eORhL7NAS59e2KNwSwPzjABDyHO/My+z5+g4OGj3Z6vkDHffqxCvgDe7RILwhAgLhJwEVDAbKlQ8ZFwZE6hTmuBXfPfXl9f/nJQ4XORopQNdLRdkq2NTM4QTd+ub6WtnI9vDoHODPQv0TrvjqEEMo4vQH8wbFDfX/3hX15N/YDvkU/hERC9AmP/08Eyv1E/kKIBfIABjf7fwKKAsB8OALBhwF9fYN0dQc5DH7+trwmhoIFgnqEAre9BQfIg0S8fbeMNET8QTrWgAL6B8Q/iTr5U8M9BUNxfQPAvkEEwwrs+vE0vDhJPrn6O/rI/tSwu30+t4U4f32P7jv9938DRkP1Mgb9esHzuL15QLp6+MP2QfdAgTUEwH72AXaCBby3cPu1dASBR4rB+n/T/MzBBz+/AZnICgUAwEJ7wsa+PYMAR5b/svQ6/kq9hMS+P4TDzI0IgQqzPLDFuvq3B4XGQfwGPYqFbEKKw/Z9gDQHxD+MRCB9xBw7MrfTw4e+c3Q/jjg5+EEJvo2MNUaJCT/4wncK/Qf/i0DSSb1FpPTE/cwJRAJ7gDkQfDkMAvh6T4ABQHa9hQBKxIFDeUOBdYB8/8i9M8T4/obv93+9vcTCQjj9vD52/Mg+U8M6x0sDAFPLAIhCcUO9Cs08EjhT6/M7A3m3BdBFxf01Bky+PDu4NL3+Q3X4/kHGSAH39L0xRM7I9W98/bjzd7tDfyuJ+oTBq/62gjy4/3D//Qs6U3rNws2BN0hAAkfz+zM3hcFKAlLDuD0JPwILeIg/DcHAvIMHqvlFQgzGy8YINkG/QYcE/z/NiH6IkEo9/UFAAIm8erZ6bgg//cJCwotIMcJGBYk/wDh+egRpucS+BUVChnwGMEbAOveVBsdAfbi+QwV+g0jAlj25xoUFFQIztv1O+rkPdQf0tu7NvAIH+cWMtPp7zIM9REc7djK+QLyDuj+Fg5HMeoZAT0eB7IW+//U3wQV5esOArL1MskqNeAG47LtAwbG/BPh8ccT7SEIIDU7EssWFhTwHf339MnDHvzcHPjkCPrNIRzEA1UD5gHbCQ=="], ["ndole", "LPAAEhpGzDXfOhKf2BgB2CT+9zwh+DCzNBsNzwjSFeABDvvATb3QAiDuVfYH48/aGgXe/PYfF+0d8c8N9gDe9s/tKhX1UwtL0evo5Cn3O3nn7OD5f/AXoRjc3zT90ggGAe/d/wXvC+IsMEHn1+cHHd3aFeXuHM7mCgbrwSn6G8FFQQ7OHv/vHycZCPnO1Pe7DiftDgb71lJSOSj7Hdf7EsfLGbgGGgXD3vDvBqoi+h/oCvIStczX7waRjBD1XU7TPvtHuAf42w/fE+nfLMcAFBHqEf0NHthH8wM17iLh/BgYFBbR7rAbG0z4EuwrBUcbKzTvSf3/GOzpHujcxvQB8gxG9RASIB33ChHWsjP69d407/vD1wkcI/z19hDM4/gj8uAwzvzOxtfRL9kR+d1JDPAV7un8G+omG/wb0wMJ1EjJKBXwAvO97unyPO3fJs1g/FDL0zMPORPzBgjkNQ4FEsTz4+r23vAAzzD8J7HlJ+0MAxjf/eYq7+I0/wjzOu4GGDnpDQZPLhEbFDwA1wD/Gu3MAgEWu/sHG9kXGA/Y/DoWFCYm4xL/5RLg8PTsPD4JuPHT3RbeE0JTDxY/FA746gghASnCAcnqQRlD+Svy5fjiVuIV+/Lu9v8bzAvO9jbE5OwO8AvZxavgv+P7/wlQJOL/8TPx7fna/xANEuIjwQ/k+hPxxCQs3vkV9eTpDQfrAfMC2TIY9v/r/+38JRry79Xz9WA/8B4KJmH72+ITo5/c7OkcKCTWHwMjpUrf9+0iKQkU4vf16doSB9ElDRYv5jA17xPl6w0K9vEX5yr63BraIO25CeP4MDsB4OIiJMESAQPZLtPo3L0YFTXRBDfs/g34Btj73Q8mIOsBLRvbb8zm48MFHOLb9/AT7/QU6NwK2OLT7gAhu+3a1+EfC/voHgz5EtQIDg3uGyX3B+4k5RgUH9QC3uH15QMJJi0fGfAnCQXm0wQr/BpBAx08+RHF7PP86BXTJwPVGrr/7OUTLd44FhPsysD+7Bn2DAYgJ/LQJPwcBvvg4u7u/unhTr/vNTru0zYvIsgN4c7z6/LoDc0EFuTE/OT+CvEk4wtZ4tEGBworysgF0fMV7fjtCwImFAQVDQP9BAsNAz75KDwS9dnxIgkZNuPzFvrr7BPg5R7q/SonAFIIMNPMHR/x8087Jh8iNM4Q1hsFyDQqQeUC1egIM+QPAFUe3/TyFsPZxujpABr/8vdO3hLQ7RvH+/MvFtDorfn8+wYB6yv0FfXu1Pbu8AY5Dyjm4gobBQIK9SvL3gjWCCU10+7ZAgwbKRdUGe3oQfPJGQkWB/z9/+XT9d8IweATYQLj3gpgCidLDg3m6vYGBAndJvjQvQLU9AMEHA=="], ["ndole", "EBoAPu5EAizEV/wm16oi7hL1AAjLD90KACru2SD5Of4hHdLXEebj9ywU29sEGg0dPxsI3AIKKPcTILsgIAQAHTn/Afb7/P79FwcEs/fhLv4LDB3wIunPCs31BTnz+Bfh6RDy+AMSAA4N1MYWDBv42Pf1E+4nCzz1BhoG3OTNDCUcIvkWyvjiLtTk2Q3M7dnp7vMCEMIc5w0XACARH8/8FPj+DSS9ACrr1tk4Bugy4AtbAPYzzRb7AOHt69j/FuwI1hD67CaQD9XZAwYN7/cu5tcbLdsSI9UU9xjoCNj65y4rHAyvP/vvLibK8uDyF/37Bu3y4TkKz/QhMRwW8kPm/e4Q8wsb4ggP8gg9F+7iAQES/CDszAQVGQAQE/ncFunzFefqzhEf8fh4UOYN8gbSNuo14PkWTu8r8wT4J0MnHiH12ebw/g8aFewhHTv05rlC8AjnMQ3zAwkgwwnoHDf6BxgkKPv5wdob9FIJAPf37fnhAvr/8f0tLRNSFh5x+hff9BAa6gX+++sIWibn1Qn80ub3GyH9UBvV9OoTAS3lAQkJ4xkJzBjT1NYgSfTqHP7Wy83+A/np5O3uE+n07w3NJxb/MxTc+vPeJ6864SoY9ekwE+TvBx8o8Lfr37PsIQ3X7KgV59zNCC3V4UAm9WQT2Cs1Fe/r8xYBtymw+xE02ycLHBMZzwMq7SoX+wrZFDbk1ePZ6vE9+AgHJAL5Dx4KB//69A85Hf3z8yta8CII/QvKGvANE/3MEgDj1/wTIy8EAQIH9OUSEfDYGurKHgVL0jtIN/INySz++fDuDiEfETqxDz3GItz3Cfy59NE89gkTDMD2HTY7yODsIwU26vLuQPUAPfTbtvcpEOITAR/pQPsiIw0S/NTEBuMI6hDS/Bnc/Anm7gEYIvQEHx84BPNIA+pN7A/S78r5MtbJH/z1C/oaNOIF+u4i8OUt1ysUCPtN6hfgv/naDPIyJwblGgf5LRr5yC04/QIBLQ3j5SgJEf0aEOsRvvIP8AUA1RMYBN7sF/DVAiUg4PMqKPYYIhgrM/79CgXlFOf0BN77H/b7Ah3GMt7U1zXW1eTH1gr6+roe694F8fQu6u41LNfy8EAsMPnUH/gT49tC3jnbBB6yuNDz8+YW/sLY7OBB29wb8+vSyP/i/wMaGf3bROoH79If1vDn6SvQ6TL1F+fYAuUZ7yIECRLY8ujh5/7z8tuu9wod7MtG+DPZHebp89jaCfEW3wfi8d7x8Qr9L0TP8+b20NPy28b20QkVFMTs7AIR+wOBwtERBzvTEgYCDekQzd/z+vIv0gsqEQrqOjj68g/sH9wY1AE0ICrW8TYP3PoP2eQT3moAAQTH/BQh1Mr7/8hECA=="], ["ndole", "xfX/MfU3AhXxROTN3xv/ChYEIxMW2eIWEfBZEzMGBP8P3Bzm+PH6BDIP0iPi+AMHJ9vXvQAVE8zHDM0VEsT35AngHQMAJMlNDDLR8wgV5A4e5h7DCBrrJwYDA+/MwdHs9PU2+QbX8jHtPkbRAv3tDfn4FjD3OdbjHfHGHfscLBn47TohDBolKh8OD+RC/9PeCv4C3/3Y8S4DDBbrHQ35BuUN6s0Q5RkTBRHnNP3oGA8KGfb92ewU5v80A0jg1ijT+QL4/P4k+cy+BukdMdzgGvAL/v//MM/F9PgJEwD7xyTsRB0Oz/L8DekAMRsl8vgWJR4V8fUU2eUD7Q0b/P7R+vECBBga6TAR9v4ND0cd7zkKGf753drfyAPVBA4DDBoT4u8k3tMe5+zr5iLr/yAhAUgK0gf8uOPa6fQgDePy5yIPEBkz7yD4EwDmAevw9hQVMf3mEAkIHgPsEyzq/bT73bsX6hE9J7nnCyJU0OW88B0k7yEB8gXx5fDz+APcKvbMC/kWHPs12dTVDh3+6BvyO9jyEuAc5hkqFcwaHv/5A/gD+iXp9gzv9BTw//H0Bdch2TcFRvIGGOnqFAIQKAf54PE1G+0RGRzsCvf06Cbr+Cvp+BUUICLyDABAKtci9DLyEOTf/ykq28oH7CssO+NECfz8IfTMABHSFfEsuvPs9gD34OAt9xT/Af/CAtsIAuEK7A/y7wMN9ibwK/MQ9CbTHva77BEM8wX6KuALBh3Z5BwJ+QxiGxvrNwYgNN/5Cq8c2+QsxQIN+c3jwwMm9wIA+tr37vnYIswY5NXo7Urs8tcz7QvpFQPq7wj/NBYhysgV9csdIPEZ4PnsDQ3w/fT6DOUOwUsjSwTlH/ch7Q74/97v79IU8ygK/vPyJNISgdT5zRsAEQP9DiDyFAgd4AzJ1eAF5ggDJz4FFfjt9B9C6CgM2Q3zx+EVLxwh/Pb+4/QPBCzr6PsAAvUOAf/57tu6+PUg9eLSz/n04O3sEPpO9e8kE7sE9sjzHfH9Id4mAlj68Roy7ELwNrHDC8UBEdAIvxD+tSIXK7oFBMsLEAap5s/3JdkQRdcY9BDd+Qfw3vre9RoF+OIX9d7x/xv01g/5Qfki2f7LEDPpBx3o3ewSCTMDGQvh0gMKMgbcCCEf/S8a0xLX9uKvUdXtCv3oxx72F/MiNwbUKvzUwOr5QeMCFpAUSOIS/+4H5bQFvfUc4+DDIjL67sUC/yfsFh5HEC8J3iH/FffGEAUC8PIaB/PuD+oWBQX6LUHVEvsAD+YfDO4M6dT+7xcPDeg9KDUIPhwf8Bz5/u3eWRgfKgDp/fPrIBDtPPD//iXMPBJSDfPvCDQABqnRLyQZ7jTPxNbxFwQT4g=="], ["eru", "0tcBLQswDSU9Nfny8AQ72fhGzssCCO0r+xMO4d8hB/mZ7BHzD9ur6RPtG+8L0BMWy+Ln5yHL2bQjCz8QxoEOORcYOCrmFunm/dfgEev5ICYLyDEd6kvpJw2yCBnG4Rf23Ov17xgWLPoG5dvtDd4H3kD83CoN8Tw+6jcHzgrsFiMW1eAE5eohDxoKDOwiHOn9DtHx6O8KCBgnNgzcDDz949381Z4G9gzayiPI5CY990oL/ULdwQEjAPIs4x38FSfQAwkZ5x8xNfUaLQIoE9D0Duf0HAgETN0Q8tfr/9s5+BHRI/0yDPD+nvjBFgsb7R3w5hYF81ZPFivJtwEQuSUU/PjtLDf7Jf4ExbUP5BTu/Qsy1ybDFiQO8+3y7vcPQvlly8nY5TARtBHZBAom7vEkDg4zFDH49yUP1/bf0zQGLiQ7IPPltjJANkYcwd369QrlA+jy1vjGJOXZGv8YFsIxFse+IfoRIEDpGu3e/+rfueoZMP38J/gt9xkD9zrKHdH5sj8cCQ0fCRcB8vqpyyW8M/0pCFDgGykMHwzUvhn159a1/hbbHx26vOn9G/ERFCTpxvbJ4+z/EukuCPwoCxTaKQwwzr38vhkjFf3EAPg4Ce+xAfToEDn39urn1ubb4/gB4f23K+os+t3TK//oZe/8DO/09zSsGUHaBO47+Rfq9CMK/d/5FOfkFBKx57be2r70OPDj0RUQPQu1Qg377TCk9vkMwM+iTB7n1+MeEs7328YN8BZHQ/gWMPwiGC3aEQ0+8fOBL9UO678H7Q8RGzsR9wYsAPn3+93fvuES9Q4TA/8F8/DgyAH5HfcdC+oN/uoGzyL7xRcm4Ov6yhgEB9vo0zITvygDGB4S3usY+BkJ8+42POJS+PQsARoR0gcwG/gTCD4a7P/50iUQJdoYIS448wYqtfXzUtXu+PIA0hO8B9HNC+/+Ei7aDf0B4jtN7NM12Sr7EyMJD0AEutge6+3SJyAcvNHbIwckAhMMUcQOMPMaDsTV3M8w/SDi20QHOgEBBf4iBAf7GdElzQYL+Pz5uRL10xPx0RND6zIhFSfbC/MZWh62CdwK6B0pwvQkHA+65Q743wbX1wXtDdjtCggLA/ExAM0s7vAZ5f0AMCzoVwDyDA7zHTjqCvhJJxMCKfwXAtv8Bi3p8fXZ9NKlDuoTF+vPzx0QHPIC/REc/wc9H777RNbBw77xzM7l/fY+Tdnc+PbJLcMpDC/nHkgN6z737+rxBRMmL9vgyQ/9ltjgBdj2BsP948AEJhOZUxAJJxkHQugvJ+MU+PL6RuIc+yY/3jwJ8enVUyr1Jzte8Nq7FzIyR/f/9yAF9OkoG9c2/sr2A+xM7BQGSxb19ugW7PcuEg=="], ["peanut", "2N8AMPTa+bkI20sc9QfME+goHf3z6P4CGhkD9QL11wsEl8c/SikF+ti1Hr0m69e6Sh/08T/g7QUFLP3w2SJBzP3l8u+p6uf0GyQFIbwYz/zs/v8KNOsJKBgUGvD0Evo+7SUFKT/pKfc/GxYOFjUDTPrVFPz2/EQz+/K2/tz/EAE687zV3yDuEkXV+yICAw3j3hLLy18n0fvxAx4NOTXXEu/7Rwzu5QE39Sgg9d3X2KfM9AAj7cT53AkxTBUbFAYguyIP5xflA98KIzo11fFSEvfr6Pvy6Ma7DB4LCyUBBD8DObntywwIH+kz4C3MGPXHMBcL+jsD/rUGR93z7wIp8ezxBdg2DDYj6AngJf31/NzFCMHQO/c+TQH0vGPC1Pbu2Aga5v0FAznvsbAbKfdF3z04Ke4l/9DW2Q89KlTz1vUNslzT+DTBJA/d/jOsPuPT3if2APPt6RQCGygMxxsf/AoLGzQtH+0B9DTRxkrt7Awu2uDsHO/819Af4PYe8BonBPjmFi3T6N4xLygS9zLzEeME59Xs3Af8CxAW7En06v38nsv9/8fzJCP46+xEBRIsF/PwDBAF8isVEC6+CRQq0y8SEKbn5gjpFuYytPfz9j0TA+0wEQfqPx7uzA4e/jYJ6QkFBiYJICXv90DS4tbYAe9b6xANKOci3x0uIf07AewcMwb1tSOx/+pOCfK3E+rm9NP9Gzi72SoM6+8X1/UIRvfV5hwV9hLw9k3X8ybfNfX7FP6oHg7G9AoM7hA5Hb7++vctyCz9D0Ho7DwFO70O5SPzfyEs0+4lMhLdBUPr4uGrAvED6AbwC/tD8wzqDsny+PppFer07aED7Qni6QoGzyPGFPP14AvqHMEAPg0MCe8htKQYvxu+KB/QNOC1+8X1Os0XHQIG+HYVyeXkGdjyG/fWKDb5Vef+JOsQ/e8I5fbz+t3e19vu4u0G7RaXEM4xBxsi9dYmLNfMAx4S9/AG6OlCIwUT3xcWri6krP0OsRC96anx4TYVEen4BlVE/vveK/UJG6g7BdPHBeQA6RLOtA/6w80mVgoM/gsG9RgsEQpTHZc4DwrsKQXZNTYXBPXl9vsO/hvm6O74tPXo+ToR49Qa8MvN1Bj1JhDvOO3jDBWpIdrlCksI9hvm0BAI4zj89/6XHEcgK+HsSNPdIBP43iEOIA4J7jASE9He/w/i6hsb1QnY3bzfNKK8xhXqtwUR5OLGtUbhFg7oCxXmOu/i/OC7CATqK8ESF9zzQP4k8hpd8io9MC8DHOgoz+EA8EbuITjq0Abd0BoX2wYj0OUcCC3vEgEFI/LW+/H/AxoGyjP69zMDBgQB5QkvNRf5EkMc8Av1BOb7pCT9//f1Ng/3DQ=="], ["peanut", "RBEB/SQM/MLB2vsYCNYUJDj4FdTs7SwMGgLVLO45uATj7QRY4x3i+98JFg4FBgX8DAc6LQvh8QDpMQ/8KhkRBBMjEf/Eyg4JIQYm8c09w8sB8/4A9sIqDu392+cGDO0ZAijjIxPqFd0iyA8r5R0g8t8Et6oP8QPs/ekcFxjCsw0O0u/l3ioX9+7kOAW/yQVB5Owu9hpk4fPgCgQNBeQa8OoK9k/pPwHOFNMI+0Lu0dM3EtjLzwoSFCETD9fv+dAW/Zzu/xDTDCAoOSf5AAkjD9n49oEBCQj79/7MERIOHgAJ7RIFHjHFIwLvCB/YNfkh9dH/BCAc9xsY/xcjbQcL5Anv3svs7/vx2/TtUd/7MBj+zfnNACcG5+/0J9oLEdHA78/W/jo5NAwW/yH0///UK9862r4PFxrp6RjOKRYKMJdvCgHw/xUsMMr5Cx8JyP6S6vQfIdbq1QsAFvMj1hLDBlkTIxjzHmYRBM3l9h4nDRbt3qvlSBYZ3i33zV0J2/bw+AYNVPXIEt8KCe/13Nca5e0ryt/sPhgG3Aba+sT7wRHI6KAC3vQT/ewO7xoZwJXeDdYcFAT96QvlyPTOFBYMOcYRHN7rxgPCtBUjCzPEA8pw9efsFQv4ET/p0QwG9QwIE1AOQvLyFGYa8A4WR9Dm7u/fQS3iA/8j7hTs+/oVKTsNIw/z8iEyBywWzAQo4igMAAfgBOAg/eW/zyX46AUV2DYw6vgFPTL00EAJ8+/3EkRCIBL37NEFAfbv7iMr7P8a5Qz3Kh8iNhfpWwYVGAf4AuQGGfPw2/gmOwvmG9wUCRPMHBkn7Lj8BQ7/5tvfFAgZDDHv4xkjFew2EOQ5whUM/jUQDgHv2Qj4wDba0vzjySdDKRDgG7Ud7kHJEO0QWQ0FIOcnB/7A/gnZvenb6vD6SyjLEfntDAQQHOrO6rf1cPQGEsoLGS4H4SkW7OrROBQ02vPwMfHjMf0e47L8Uf/nBiUERBIWDDPbCij/Bhby8mPtHCruAvw1D+8S3P3pIfHl8O3d89kB0ADnOAEH1DAPHe7q/QTf8iAcBFHSIssWLt0b0+jp3jsS+ULwJ7nnI+7eAPXkQP8JCfTv3xG3+knKvyv+6hc9/wAf7N0Wztzu9APsDP0PRiQGGs6oD8n7Ahn7J9LUABsc7gga/y4VKs7ey/C+BRnQDUopPczI0yP4FkARyf38H/LoLhH+9fPQOuEt9vn7AOIF4xYVFfjItfzYxDoEDcQP/y0dHPjLONPvLQcSDBO1q+b0IAjLFA0ErugAM/PatNC64kL29/j21y3k/+gl2vo1uA7f5hr9/NUkBxv3B0PVBAg7NCXR+woV3fUNDFTo++T1nd8kFDXICiHG7g=="], ["peanut", "AvgC6L7syc7KqPf4TxDIJC4hUfPAJiWYCSUHxQUWDARI9BP57DEHvQjl1h2xCzKiBS75AzsB4+7yLiIqBx0n9dfzy+QD0LUAEib1yuEQ/kc03Jrf4f25IcEN/dYC8ecatfkBOjQQB+zg3/pP8Bo8Acv9DLUz4TMA5yrEDDS64N76/dwqkf7w7vfLCjUUCOsa5w0MVTdiGeuzAQ8C9BHr+v/c7CwVAiD5GzMJugzo2NnNRjcHJ8Ln8UMhyx/hBuz55RsPCM6nBOwkB/617EBw9hwKTN8aBu/fAw/2acH//hDWs90GAScJXCQj2+zsPgnBKfn7HyD4CN0Q+ubNPybhBAz9ufPvFeoZAK3c5fkm+e/gMUnv1i8CBS4N9Pv05uXYNwopAPseH/FJ8yPaD8P98/Ea/bU2OBnXGeLTNr4OKtEF8UE3DBoXCdECBCLNEant7aP4N+McC/P1Eevx6T3/ITYQMkXs+Sg/NOrvpvHyDf0LMV8JROzgFvMN7gxYTAjWJ8cTFPwEHeAMDf/ELOvu9Q7PHvXS/vsiDkPkEBbD8hLv2hrlufwG9OINAr76zhAX6fc+GvQGNPXG8PHLPBrR2wsiRTIX7fbf/bov+tzgArR/67UgCPy4SPEt9fQKGA0FQtIgyPzhOOIb3O7xwePoDBL1K/YtGgI2sNH1Eh1S4t775g30+imTB8vwDCrz/x/sCgL2/McREPT+BykSDR4tPvLaJkUk7Rn3GbzQafkJ5v8OZg4fEd0y5+8E2gUWAv9WIQgF8jcZOBgUQC3rShvnFy7WCRLr0RQTCCznMbbH9vnbNNjbzzkT6Bb0zf4mFRT//+0gTeA0CPdAKAnyAMj/PwcgOdLmyiH8Li0NA9Lq1ho6Lhf9yADj9wDgChTtS735I/wWLfsPM9r4LPnGRO0yHSX//R7iE7orzN/l9CToDiH7EeEezOX26PhS0vTm7dBLOx37LBIUQe4VSOfM5RZtHyQeNhR62DPaz0Po4/YSxu3mAQ7+2DDH6vYf/iUVz+lQqqTd48IgIv4cFfAcElD/1ArLMBgaUhcLBQz5LegM9C4BGfATnBbwMh4WHRTb4sIXJOrs8+c56xvrwtPZY8ULGse1FWxF6PC74lPRvfng7/cPIQQsxcULMv8L1LBJ4sHZBufvAMwO0OQBCNg/ICAA5yC77RPYI+kBAN7s5jH/NzgOoODO5f38Fq8AB/Th8+fYutPeDPsMM77w3hX2DzDfAdqvL87yI+1BEw/4uMzlKvEKwBLjxfK2CPgd5ytExui7CAOx0RzwFh0hLvY399fiQRwPyaPsyPSxvCdBufU6RODr+/wt8UP9DQLsKBYbARzLFUHxHOP/8v7/VxANzfoCFQ=="], ["fufu", "Ft3/tgy8J8zr9hltDPoRveAPKPI+8wIr9fXRCCUf6hUo7uAazBBG+S7rClIizeASMgMWKyIg7zkHI+nv2zdOvzABFvT3/VPlzDv4yLApDu4D989HvSYQXjkbFOUS89sC1edOCcb+CNve7PHu+xMC+S5H5cnz5+ry8OjqSLIgDQG/yOvrK940tv86CQoLQcgU4CXy9+4oGcPN3aM92N3uzw8AAwEXDQISNQL+27mbJLXuCBjU+/ec7d8JOeDO4ejYFfgBMdT8Qh0fGbrrBzMxBAnv3B3R3z4UvQ7Z9Q8ZDO34txrc1E0NJaUvHxjt6CpM8RDEC9r7HYEyxOz6B9kXCPzpGeP5A9j0FAyrEgTu5Cv+yuo9Efjsz/8ZEf8J7hHR/y3wKRLkx0A22iIW5+sR7u8YDjPjCkDtHes5/Ke1BBPvH0bl8OzpO988xfpd6QQhCDUMDAMJAVnj6vvPEDsbAgfwIRMXwi0UFfn4DArjyO8sxeEX4P4cGhDoCdzzJDll68LS1SQq6AZGE88WTitdFyEA+ycbLQbh5DX7LhAAA+0PIi3iL/33AAn68SYlMuQUS/M6BdO9Chi1+PXcEsRFWxHfrR//Ahr67kj68+3TMRTULUsn1hHs2C7+xiXlAflBICIn4QLrEBXw+x7e1JIL8/ZA9/76P/rV4Pr5R9DeDvH4EPW/QA4GI9MkIC/5Bv5E8wjjNRvSqy8pEOjj5eAEACr/G/XTBcioC67VGjg8BRol/eK02xAQ9Afsr/ZF4sjj7P0Q6fsb/zf5ITAuowYMM9zWFAUeHt/yHg7cIOvb7von+BUP9+IT6AT75h3BDxfbWuH0HrmmCArp+/oO/wgA8s0QHPP+JvoSzV0FBetI3CoC7DDqG9bnHQQbEMrxugnQ+g0ABQEXKSIDPlTk+e7S/NHYHcg7C9f+1E4DTe4HCScd6hC7Beu0+PX0MNP0MxHS5gMjP/neAtPtKs/eFfoeF8ve5tr5/RXX+tEFyBW3HcwJ9AXg2iz6/fQPNvYbwTsh2vMFFxY+19u96ybOydyl5R36LcbMMTzo+kbz/BUz7yL9CQ8G4vThsTUCFB0iEt47ENsd5PsA+Sf5DdhMBPvR8TbtpRwCDsvQIp/7DTk0IvwK7joi5PHl8wT8JevG2uYF++7qBN3v5AEY/gZ++emkEBBA4Q0MAddGK/wbChXa7CUH+RzN6gkX2x/4IS80KP4NMfxq1fPyHhhC6+oA8xMc9xzG0gjuJx8EBegX3B4AFfMlLhTyD9zS5ej82vQGCxtP+AGsHRX6HEAN6AsQEs6hK/4EMQYBBRXbr7LaBE1U2MjMDh0T1f8w9t/K9QHV6xXxBwIIFiQTDNX1DiodCQTiAQ=="], ["fufu", "HAP/8NPkIxUP+uZb/P30o8b7/tbN7k779snJETUxAN8XGQNBpK/jCenJ0FFxleD2KOr++wsz9tAiFyu1jgQU2Avr3gIJwg0CGBAPCvfvHyMK/oLv1fo3bQUXCtbW4/oT171/Avzf4xYRKey+V/PlAh0vyh/cHa7dFADhSYYLSxPbKCFDTOj1xAv/9js+KGc4qw8VLwL/KfCnHgTRKAkADN8FFuRUtOoVAiPN/QLf/9P41gbXIuXdJPknB/wgiLSXEVEScRBVE+QbLfQpFTDoygfm1R/jzSzw+wLYLihS+97V6gWoG+YE3K8gAS7rBy0b1ggzUgwoIL0BwNH9Wsc40nLf9fP7Hdvb2/W8INtBvFyS3hA+MyPE2QMr6tY8GPsZAN5qFTT3FRE8CiHA7jO16nYLVAtZsjUE0hz2Fdf17OcDE//8+uPe6S9U/dxSySXPFSH89xu5+ua0+wsYIET5ze4E6+3o1+TlEykD9vYJ++JC5ur3AesRL+u0LRGyLyj3vvX/Cv3gbfLt5NbyKKkjFQoHOig7AgIo9cUTGM4tSuon6d/w6tvF3hjX9AAdG53hF+z4H6D2MhikH+Pezw0PzccVCzQkHjBPC9o5IPbNNAYWJTcd6PToHkTwDBXTBfE1Atn+/tLhOefizxgwttXfE/32B//qNhPmFQfcOO739wQR6vviUwyPW/zfFu3y5Nkh/R4X6AAGrwQSuwL9LdC8wd9U4R7Z3SLZ8uTPPjRNPikt7/EVAExMyQY6v+EG4vivrNMB7MkxGPwg5Qcj6JvpuLT75xgcVK/v18cPRdv6vSJH/U8B2uww9Qv9+nYJJHkS+BAb70K0BqyaMtkhHfsx7eIZK0ZWNA3+3jzj4TxQpCYFHz4r/As0uSsF0N4gudAQvezc1QbTNCsE9O3f/RP1H+nE5QMw56spDvAB8j3v4CAoCRnMLc2eMPE42R4X1QIbHpwKB+3PaMO8M5HR+aY/HeXzBvbA4zwJ//fiMirC+ODbHQs3HSsgbvbLFgjSBfobDQj/HOYJ4QspHSzdziG4zwNTHMQNI0HoM+XRFfTb+NLO8yX9Y8QbvPM8MwAyMQ8i+wbw7svPE0gMM7kowvHMxBMtvUrzF8EIfejmohfPSBMrJfvP5M4Y3vzp8fQW8zMMJzcXBK4CsxtMz9Le2OgQCcAP0PsB0LZM+FVKAf0l4+Le1/cQydX21N8x/DQQL+anLvXbBviu5Awlwh1mHw5C3Vtc5y70++IaGcZlxlYTsuXJ+QICK+fvJRASsgQXRxcF+wk3C9gQBgUkOxj2xdXwKhL69Pn6Fd0tEezrGBbSCvOtBJ7jEyMw8Lbk+DQa9eXm+ukrRjUt6a3tFuhjs0obMw=="], ["jollof", "4SsAyQMOnfTwI/P+Ctf3FcwO4Pb2E+buQykV0cgAGTEEL6XN52QY+u45MSWjLTrqCPj0Q9cLOELXpfbkJvXM17YQUs4E4CPW+83gBxkB6zU3D9fzE7fjAKkWuzcH+wIKAzjSI+nz7gaXvfT73UrkErPMFem5GvzSBd/6ABcy6/S0IhI63PYh/fYG/evf1foZ/dHCz/UXHrnJGQcp2Okl5hHtJD8hBg4IsLjk5w5DAEUYI8v/EgMgou+TCRoDHgk1DwYB3MXd+W0xIArY7N4U/jfNDQHICf4OE/xWD8C17s3+5s4f6Az1Ow7gEixEFQj0yDSv8cDay9m5WOXaEOLNvP7W8fXb+/bkGbItztsbPgEqCkAEBPozBODjJdvJKEDm+ewE2fneS2roug4u/M/KF9zVAEPMHf/H+h1VBg3j5P7sLfgl5TIM8ND4Czf3/fIp8Q4lGzz6TP8a/dr+AxgKCyXHLe0PKuz/K9qBCegvW6nOK+cV1OnbDyMhAQAqRvgXV7IP1Ef+/wUQCiHWwBj17iP46twN68MPFfrx2+P18BkT2/cxzRAP/vUUyS/8GADcKAkVzykDDQo3Fgf05TIDAygjLgnWDuoA5OY1BNvlCMAcyun3u+8CAgdAERrpIeMYByIUtBnTF/IADpz9CRMaGBDqHe4yzuYsIcfwB/X97v8iqSkG+OBZL7Qo3/1AEiIVO87vuM3SDPTCRCD85zFL90NbKy/wBRfsE+6pAAzXybTPDjW/A/QPGQIIG3Y1DSxJIhMLAAb6LChJ0d0IOfoZFkj54/8aAxImHSwNCunezAoN3BsBJRPWC/AryAQTJtEfStzT7QHSKer20S8YBC0XGB8BGtbyDyIIOA7o2QAFD7QF+CjiJA3wDvfk2fkBYjED5lcc2ADUHOEcFSs+DeQU9Eky97/tODH44TT13g0U3v0lzNNa0xf53OcWGOYQFUEaAB/45eA6BPbv9WIhA/bq9SkQGtb8DML/exXUA/sTziQ3wzMVHdrRDiMV5NT+95X+7hf1K/T4uloAA9461vRfPMrc2i7cyxIX7AcWAtXR//rJuBYG6T3C3Df+9cUBnyQb7usJSgxEwBAXCRzWFsEb4L3YGwNRCCZFHDrl2OIDANLhCP7w8akZ8uPZQSLkE9U4mhRCBx8v1MjkMBJlCHbmRQ5Cz+Yk49XQ+VTpNyzJL0/+HMYnAusF/gHM5NqkGtcgHQ/pHu4h2ibv2QPn6jcI3ffpJCoD/PUKvv/aCvDt+RMmESQfNTQZ1fMgvhDTHBUB0/gY4xnSwfgEFNIo/+nz+Lrw5dsjlcoC4+q7DPwPFzY1AS4SQzgPHCWrIOdC6xuR/x4WDPbfDssfwxX+ONTgFw=="], ["jollof", "wNf+HwofUuEQ7yk0xPD23R7ABAge6+v927sG28sB3zgl7wwmuUsUVc0O0BH0JQgoKQkI7NeyEenx5OH4MyoIEfL+9uHiKMXczCzaPewG7NPn2iv2G+VBD94DLu3iSCHqDt337un51KrbvPnw8NTm6uoP0g3AwdHzFwhDQr0lFvzX6QQC3gb8AeYMCPGtKRknGsMW6vHg2wAg7v710grmMtYevQP6+BoO8MsDHN0jQAEHJNgo7jH3+PT4N9Tf7c8FAhHsOQL7Duc+8QMZVyfyCwrlpv/O+TXv+Nvv7fn+6OEYAQs0/goq8Q4nDAEK4wIJ0SpCyOQGFhPiMwFHBoEvyCn68x4F4Nz7Cews9RHdF/P3K/blIbbo7gYEAAEt+MLO1yP1N+AOPi3i6hodTundBMQKGQK2789D6CQrBA4hB7kPBfgxBOEUGunk2AlA9wE1LRojTd4BGR059gYK1fb/O+/y4PQEFQntysvq6DES3kPozYX37tAL9eTd1/XqugkY9P8H6eLJMebS5QsYHtr03Cj0KdPp0fPx0An97OciDwQbK+/jICDcM7UBFuxEqOUhMPoQ59rmIdYD4Rbp4w0hBsz6Fx3c4DDaAzcg6A3gBybp7u8BJupOQQ3zCukd4j0uMCIN/uMIBe439djpJ/jwMNkN6tQZEIQ/CbsANhz8HTgt+9Q1EfQ5JFoEIADv6Ob0r+Ud79f93rwpJ+cGE90b2x8W/g8bGLstDCYcGgz1NSTx/i0R8/Pi2gToS7gm7kPzOBoVSwIbyBK/DxXaG+LoR7f6+wkt0gAF6CUT7i3/+89J9tkXG8XZ0jsCEB4tPO8i7SAfEhP9/R0M74QHEvn0/vvaCMXm8PkQ5wUJGgMGveQd6f8T5fbo0N5kMOMSzCb0LiTuHQTPRxElB/8s3fK62xYFEv762yX82s381dzb0R/G0EYiIlo2LibmPekFsD/L0CMdLMTdKA/wtOMODd4HD93P5wT/wAH+8dX9KhD5DCj6OEboEgMsBus9Fev4BxQD+Pz1JuD+BfDU4AU15wv4Pq0oLhgPJSI6FCnwCvonEg7wxglM/VAS3OkG6AgTHzEO3fIW2iMSMBHe10z1+S4T3mzwFPv/BBDO88ck9wX6zQYK3s4k5CJJBA8Y3A7Q9bAU+xn86RrPBOknL1b32yJC7u0C+/j/QffxDRrT0j4NMSPoHL79uQvzAScWwSYZOvEp7h48CPz1pAJACQGjocn+KfMIIzQyHxQJEOcswvf8EBEy7yTvBfo96zAX+Tum6uo69TgO/SYeIx3W2y3X3eQBDRry2CoOBRbR+qHq99zu9+bHLBAw/4hA2B9KDRH41R84zfMl8hAB9woB6vu7MfqvzA=="], ["jollof", "BD8A2ggzy7z+zgX92fEIKAjG/yLcFx745A3W2w+cMOv1CAYh/RUC7fY12tUPHhTc9gocKirdKgsf1TL6/gDS9dVIzevZ9dP59Kwj2uoH7eDnBOMWNdvhF+0Q+fQdf/vcChvMASIH7+L94+coz/v5Bvj547QR4CEX//cv1gL+0vn9PwTLyBPWFePitwL2yxH3NgjTEOQmxdgOFR8mtu3u+QrqOSEd3Rz45upXyDzTBBcSEsT08v7zFw7O3coBKetINO4PK/zzEBgPBwUULgoNPAI1PdlF+SYM/TfZ67jm5aw2+BwoG/cSEQTk6BEQFeXfJQzAPdvjGT8H4xDG6wAiFfcH8PcqGBUPJekl99b4D8QF7QQSNAz86Pfu6CMUJSnjzefY/dzzQO/XHdMcJAP6+SPT/Qvv+/wZ9jUV7g3wMbY4BRr19OsJAf4G/hT/AfbG49jK/TEM2hAR5ufm+Q/1D0nF/ALoD+YUJ+X1DU80DuiY+g7g+RoQE/oW+fQX3O82CiAb5xz13PI2NPvYCxT6FiDeHPvcJ8UD5BwPH7/8yQ8LvvLnGh80DAgE6hn30BodGOIn3QrC//Uj6NT8MQX+6TS2A/LXC9Qg4+/VHQwA+fwd9fq/6/gGCwj4FyUiKs4J82UV9hzoHibmBv4F+vHzKOjX99T/xBPp+wkD8iVC1QInCkr27OwG8CQf2tDAOSHc+9DL5QL8HQLw9wEmCwoF6RwV7egrA8AF5Nfq69b1YMDp2Pzt2wreAPi+HDEIDCX+J/8CEw363z0PDB/TH9ojDBEoBD/450P9HTX/BA8NGNrb8QYDL+kBAdH4E87c/hTo4w7v6hNGDPYr1OXX8xAKFi/oHdT52+ERHxXy5rnOD//yLxb5MP4BIuQA40oPWPsGD9z6BAIAB/YFEhsO5Q887gkRCPrS+DIRHf3o1//rE9Ea5x30H/EPp8j8FdT34U4g8SoV/C05J+bQ+f0UG/0HEvr4H0YV1MvoJBoKISAi7wf86QvaHu7o+vYj9tLiE/go9RMDAPsRyRRhoOEqBzEJMd/3PgT8h/Dx8Qb85wRSAzHvxgXODOfxD9Xp/YsV4/HU9hLxTxPfJPTr9SUCIN7Y2NTjAcsR9gTtK9kM3uEd6fj0D+MWBfX+weQOLTMb5BYNATPkFBsbCyfFJCMyEiz94AQb2QPd/TUpAxb67xAHFWb+7Qcu/ev3IEP78PTxIg4O6wIDAkQhDgkHF/rY/icWGwUGPgwHGsQEFx7Q0f4C6gLgBObi9g4KAO7hNF3c7R8KEk77BM0VAfMBJMTpFx7N/wH16wcg2vL26wf0/RkVBQwc5FIQ7Pkb4Bif/hsVDhwZ8R/spenv8BMJH/70Bhjf2g=="]].map(([id,s])=>[id,new Int8Array(Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer)]);
