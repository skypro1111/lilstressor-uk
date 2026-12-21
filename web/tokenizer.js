// Bit-exact JavaScript port of stressor/src/vocab.py, data.py, and infer.py decoding.
// ZERO dictionaries, ZERO external dependencies — identical tokenization & FNV-1a hashing to Python.
"use strict";

(function (root) {
  const ACUTE = "\u0301";
  const GRAVE = "\u0300";

  const UK_LOWER = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя";
  const UK_UPPER = UK_LOWER.toUpperCase();
  const UK_LETTERS = new Set((UK_LOWER + UK_UPPER).split(""));
  const VOWELS = new Set("аеєиіїоуюяАЕЄИІЇОУЮЯ".split(""));
  const APOS_CHARS = new Set("'’ʼ`´‘ʹ′".split(""));

  const EXTRA_CHARS =
    " 0123456789" +
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" +
    ".,!?;:—–-()«»\"'№%+/\\@#$&*=[]{}<>~^_|…";

  const UNK_ID = 3;
  const BYTE_OFFSET = 4;
  const CHAR_OFFSET = 260;

  const CHAR_TO_ID = new Map();
  {
    const seen = new Set();
    let idx = 0;
    for (const ch of UK_LOWER + UK_UPPER + EXTRA_CHARS) {
      if (!seen.has(ch)) {
        seen.add(ch);
        CHAR_TO_ID.set(ch, CHAR_OFFSET + idx);
        idx++;
      }
    }
  }

  const UTF8 = new TextEncoder();

  function fnv1a32(str) {
    const bytes = UTF8.encode(str);
    let h = 0x811c9dc5;
    for (let i = 0; i < bytes.length; i++) {
      h ^= bytes[i];
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  function canonicalLower(surface) {
    let out = "";
    for (let i = 0; i < surface.length; i++) {
      const ch = surface[i];
      out += APOS_CHARS.has(ch) ? "'" : ch.toLowerCase();
    }
    return out;
  }

  function encodeChar(ch) {
    if (APOS_CHARS.has(ch)) ch = "'";
    const cid = CHAR_TO_ID.get(ch);
    if (cid !== undefined) return cid;
    const b = UTF8.encode(ch);
    return b.length ? BYTE_OFFSET + b[0] : UNK_ID;
  }

  function hashWordId(surface, buckets) {
    const norm = canonicalLower(surface);
    if (!norm) return 0;
    return 1 + (fnv1a32("<" + norm + ">") % (buckets - 1));
  }

  function hashNgramIds(surface, buckets, minN, maxN, maxNgrams) {
    const norm = "<" + canonicalLower(surface) + ">";
    const L = norm.length;
    const ids = [];
    for (let n = minN; n <= maxN; n++) {
      if (L < n) continue;
      for (let i = 0; i <= L - n; i++) {
        ids.push(1 + (fnv1a32(norm.slice(i, i + n)) % (buckets - 1)));
        if (ids.length >= maxNgrams) return ids;
      }
    }
    if (ids.length === 0) {
      ids.push(1 + (fnv1a32(norm) % (buckets - 1)));
    }
    return ids;
  }

  const RE_SPACE = /^\s$/;
  const RE_ALNUM = /^[\p{L}\p{N}]$/u;

  function isUpperChar(ch) {
    return ch !== ch.toLowerCase() && ch === ch.toUpperCase();
  }

  function tokenizeText(text) {
    const n = text.length;
    const tokens = [];
    let i = 0;
    while (i < n) {
      const ch = text[i];
      if (RE_SPACE.test(ch)) {
        i++;
        continue;
      }
      if (UK_LETTERS.has(ch)) {
        const start = i;
        i++;
        while (i < n) {
          const c = text[i];
          if (UK_LETTERS.has(c)) {
            i++;
          } else if (APOS_CHARS.has(c) && i + 1 < n && UK_LETTERS.has(text[i + 1])) {
            i += 2;
          } else {
            break;
          }
        }
        const surface = text.slice(start, i);
        const vowelIndices = [];
        for (let j = 0; j < surface.length; j++) {
          if (VOWELS.has(surface[j])) vowelIndices.push(j);
        }
        tokens.push({
          start,
          end: i,
          surface,
          isUkWord: true,
          vowelIndices,
          hyphenAdjacent: false,
        });
      } else {
        const start = i;
        if (RE_ALNUM.test(ch)) {
          i++;
          while (i < n && RE_ALNUM.test(text[i]) && !UK_LETTERS.has(text[i])) {
            i++;
          }
        } else {
          i++;
        }
        tokens.push({
          start,
          end: i,
          surface: text.slice(start, i),
          isUkWord: false,
          vowelIndices: [],
          hyphenAdjacent: false,
        });
      }
    }

    for (let idx = 0; idx < tokens.length; idx++) {
      const tok = tokens[idx];
      if (!tok.isUkWord) continue;
      const leftHy = idx > 0 && tokens[idx - 1].surface === "-" && tokens[idx - 1].end === tok.start;
      const rightHy = idx + 1 < tokens.length && tokens[idx + 1].surface === "-" && tok.end === tokens[idx + 1].start;
      if (leftHy || rightHy) tok.hyphenAdjacent = true;
    }

    return tokens;
  }

  function stripStressMarks(text) {
    return text.replace(/\u0301/g, "").replace(/\u0300/g, "");
  }

  function chunkTokens(tokens, maxWords) {
    if (!tokens.length) return [];
    if (tokens.length <= maxWords) return [tokens];
    const chunks = [];
    let start = 0;
    const n = tokens.length;
    while (start < n) {
      let end = Math.min(start + maxWords, n);
      if (end < n) {
        let splitAt = -1;
        const minSplit = Math.max(start + Math.floor(maxWords / 2), start);
        for (let j = end - 1; j > minSplit; j--) {
          const s = tokens[j].surface;
          if (s === "." || s === "!" || s === "?" || s === ";" || s === "…") {
            splitAt = j + 1;
            break;
          }
        }
        if (splitAt > start) end = splitAt;
      }
      chunks.push(tokens.slice(start, end));
      start = end;
    }
    return chunks;
  }

  function buildChunkTensors(tokens, cfg) {
    const W = tokens.length;
    const maxWordChars = cfg.max_word_chars || 32;
    const wordBuckets = cfg.word_buckets || 65536;
    const ngramBuckets = cfg.ngram_buckets || 65536;
    const maxNgramsPerWord = cfg.max_ngrams_per_word || 48;

    const charIdsList = [];
    const vowelPosList = [];
    const upperPosList = [];
    const ukMaskList = [];
    const wordHashes = [];
    const ngramList = [];

    let C = 1;
    let G = 1;

    for (let wi = 0; wi < W; wi++) {
      const tok = tokens[wi];
      const surf = tok.surface.slice(0, maxWordChars);
      const cids = [];
      const upos = [];
      for (let ci = 0; ci < surf.length; ci++) {
        cids.push(encodeChar(surf[ci]));
        if (isUpperChar(surf[ci])) upos.push(ci);
      }
      if (cids.length > C) C = cids.length;
      charIdsList.push(cids);
      vowelPosList.push(tok.isUkWord ? tok.vowelIndices.filter((v) => v < maxWordChars) : []);
      upperPosList.push(upos);
      ukMaskList.push(tok.isUkWord);
      if (tok.isUkWord) {
        wordHashes.push(hashWordId(tok.surface, wordBuckets));
        const ngs = hashNgramIds(tok.surface, ngramBuckets, 3, 5, maxNgramsPerWord);
        if (ngs.length > G) G = ngs.length;
        ngramList.push(ngs);
      } else {
        wordHashes.push(0);
        ngramList.push([]);
      }
    }

    const charIds = new BigInt64Array(W * C);
    const charMask = new Uint8Array(W * C);
    const vowelMask = new Uint8Array(W * C);
    const upperMask = new Uint8Array(W * C);
    const wordMask = new Uint8Array(W);
    const ukWordMask = new Uint8Array(W);
    const wordHashIds = new BigInt64Array(W);
    const ngramIds = new BigInt64Array(W * G);

    for (let wi = 0; wi < W; wi++) {
      wordMask[wi] = 1;
      ukWordMask[wi] = ukMaskList[wi] ? 1 : 0;
      wordHashIds[wi] = BigInt(wordHashes[wi]);

      const cids = charIdsList[wi];
      const baseC = wi * C;
      for (let ci = 0; ci < cids.length; ci++) {
        charIds[baseC + ci] = BigInt(cids[ci]);
        charMask[baseC + ci] = 1;
      }
      for (const vp of vowelPosList[wi]) vowelMask[baseC + vp] = 1;
      for (const up of upperPosList[wi]) upperMask[baseC + up] = 1;

      const ngs = ngramList[wi];
      const baseG = wi * G;
      for (let gi = 0; gi < ngs.length; gi++) {
        ngramIds[baseG + gi] = BigInt(ngs[gi]);
      }
    }

    return {
      W,
      C,
      G,
      charIds,
      charMask,
      vowelMask,
      upperMask,
      wordMask,
      ukWordMask,
      wordHashIds,
      ngramIds,
    };
  }

  function decodeChunkLogits(tokens, logitsData, stride, includeMonosyllables) {
    const C = stride - 1;
    const stressPositions = [];
    const details = [];

    for (let wi = 0; wi < tokens.length; wi++) {
      const tok = tokens[wi];
      if (!tok.isUkWord || tok.vowelIndices.length === 0) continue;
      const vi = tok.vowelIndices.filter((v) => v < C);
      if (vi.length === 0) continue;

      const rowOff = wi * stride;
      const allowNoStress = tok.hyphenAdjacent || vi.length === 1;
      const candCols = allowNoStress ? vi.concat([C]) : vi.slice();

      let maxVal = -Infinity;
      for (let k = 0; k < candCols.length; k++) {
        const val = logitsData[rowOff + candCols[k]];
        if (val > maxVal) maxVal = val;
      }
      const exps = new Float64Array(candCols.length);
      let sumExp = 0;
      for (let k = 0; k < candCols.length; k++) {
        const e = Math.exp(logitsData[rowOff + candCols[k]] - maxVal);
        exps[k] = e;
        sumExp += e;
      }
      const scored = candCols.map((col, k) => ({
        idx: col === C ? -1 : col,
        prob: exps[k] / sumExp,
      }));
      scored.sort((a, b) => b.prob - a.prob);

      const best = scored[0];
      const shouldMark =
        best.idx >= 0 && (vi.length >= 2 || tok.hyphenAdjacent || !!includeMonosyllables);
      if (shouldMark) {
        stressPositions.push(tok.start + best.idx);
      }

      details.push({
        start: tok.start,
        end: tok.end,
        surface: tok.surface,
        stressIdx: shouldMark ? best.idx : null,
        confidence: best.prob,
        top2: scored.slice(0, 2),
        multisyllabic: vi.length >= 2,
      });
    }

    return { stressPositions, details };
  }

  function insertStressMarks(text, stressPositions, mark, beforeVowel) {
    if (!stressPositions.length) return text;
    const uniq = Array.from(new Set(stressPositions)).sort((a, b) => a - b);
    let out = "";
    let prev = 0;
    for (const p of uniq) {
      if (p < 0 || p >= text.length) continue;
      if (beforeVowel) {
        out += text.slice(prev, p) + mark;
        prev = p;
      } else {
        out += text.slice(prev, p + 1) + mark;
        prev = p + 1;
      }
    }
    out += text.slice(prev);
    return out;
  }

  root.StressorTokenizer = {
    ACUTE,
    GRAVE,
    fnv1a32,
    canonicalLower,
    encodeChar,
    hashWordId,
    hashNgramIds,
    tokenizeText,
    stripStressMarks,
    chunkTokens,
    buildChunkTensors,
    decodeChunkLogits,
    insertStressMarks,
  };
})(typeof self !== "undefined" ? self : globalThis);
