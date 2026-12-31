import type { Inputs } from './core';
/** ONNX inputs with a batch of one. `ort` is passed in so that the tests can use the Node build. */
export function feeds(ort: any, x: Inputs) {
  const t = (type: string, d: any, dims: number[]) => new ort.Tensor(type, d, [1, ...dims]), { agents: A, pieces: M } = x, T = 22;
  return {
    pose: t('float32', x.pose.slice(), [A, T, 3]), feats: t('float32', x.feats.slice(), [A, T, 5]), cls: t('int64', x.cls, [A]), prev: t('int64', x.prev.slice(), [A, T]),
    valid: t('bool', x.valid.slice(), [A, T]), mpose: t('float32', x.mpose, [M, 3]), mfeats: t('float32', x.mfeats, [M, 8]), mvalid: t('bool', x.mvalid, [M]),
  };
}
