// Same low-rank correction, legal action order and tie rule as transfer.PolicyHead.
const width = 256, rank = 48, screens = 16;
const center = screens * width;
const left = center + width;
const right = left + width * rank;

export function score(weights, features, frame, tie) {
  const {offset, screen, options} = frame;
  const hidden = new Float32Array(rank);
  const projection = new Float32Array(width);
  for (let i = 0; i < rank; i++) {
    let sum = 0;
    for (let j = 0; j < width; j++) {
      sum += weights[left + i * width + j] * (features[offset + j] - weights[center + j]);
    }
    hidden[i] = sum;
  }
  for (let j = 0; j < width; j++) {
    let sum = weights[screen * width + j];
    for (let i = 0; i < rank; i++) sum += weights[right + j * rank + i] * hidden[i];
    projection[j] = sum;
  }
  const scores = options.map((_, i) => {
    let sum = 0;
    const start = offset + (i + 1) * width;
    for (let j = 0; j < width; j++) sum += features[start + j] * projection[j];
    return sum;
  });
  const threshold = Math.max(...scores) - tie;
  const pick = options.find((_, i) => scores[i] >= threshold)?.[0];
  if (pick !== frame.pick) throw new Error("Python 版と採点結果が異なります。");
  return {pick, scores};
}

export function decode(base64) {
  return new Float32Array(Uint8Array.from(atob(base64), c => c.charCodeAt(0)).buffer);
}
