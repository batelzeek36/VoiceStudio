import { apiJson } from './client';
import { acquireSynthesis } from '@/lib/synthesis-lock';
import { tr } from '@/lib/i18n-text';
import { beginAppActivity } from '@/lib/app-activity';

/**
 * Convert methods (`POST /convert` `mode`): `asr` recognizes the words and
 * re-reads them in the target voice; `rvc` keeps the speaker's delivery
 * (timing, pitch contour, emotion) and changes only the voice, on a GPU worker
 * that holds the voice's trained RVC model.
 */
export type ConvertMode = 'asr' | 'rvc';

export interface ConvertResult {
  id: string;
  audio_url: string;
  /** What ASR heard; empty for a delivery-keeping (RVC) take. */
  text: string;
  duration_s: number;
  gen_time_s: number;
}

export async function convertSpeech(
  audio: File,
  profileId: string,
  matchDuration: boolean,
  signal: AbortSignal,
  mode: ConvertMode = 'asr',
): Promise<ConvertResult> {
  signal.throwIfAborted();
  const release = acquireSynthesis();
  if (!release) throw new Error(tr('tts_errors.generation_in_progress'));
  const finishActivity = beginAppActivity('synthesis');
  try {
    const body = new FormData();
    body.append('audio', audio);
    body.append('profile_id', profileId);
    body.append('match_duration', matchDuration ? '1' : '0');
    body.append('mode', mode);
    return await apiJson<ConvertResult>('/convert', { method: 'POST', body, signal });
  } finally {
    finishActivity();
    release();
  }
}

/** One voice profile linked to an RVC model on the GPU workers. */
export interface ConvertVoiceLink {
  profileId: string;
  model: string;
  /** True when the worker Convert would use advertises the model right now. */
  available: boolean;
}

/** `GET /convert/voices`: which voices can keep the speaker's delivery. */
export interface ConvertVoices {
  /** The worker (or this machine) Convert would run on. */
  target: string;
  /** False when Convert would run here, where no RVC model lives. */
  remote: boolean;
  voices: ConvertVoiceLink[];
}

const EMPTY_VOICES: ConvertVoices = { target: '', remote: false, voices: [] };
/** The worker's own name, as the picker shows it; longer is not a name. */
const MAX_LABEL = 64;

/**
 * Validate the response at the boundary. A malformed entry is dropped rather
 * than trusted, and a malformed payload reads as "no voice keeps delivery",
 * so the screen falls back to re-reading the words instead of offering a
 * method that cannot run.
 */
export function parseConvertVoices(raw: unknown): ConvertVoices {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return EMPTY_VOICES;
  const record = raw as Record<string, unknown>;
  const label = typeof record.target === 'string' ? record.target.trim() : '';
  const voices: ConvertVoiceLink[] = [];
  for (const entry of Array.isArray(record.voices) ? record.voices : []) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) continue;
    const item = entry as Record<string, unknown>;
    if (typeof item.profile_id !== 'string' || !item.profile_id) continue;
    if (typeof item.model !== 'string' || !item.model) continue;
    voices.push({
      profileId: item.profile_id,
      model: item.model,
      available: item.available === true,
    });
  }
  return {
    target: label.length <= MAX_LABEL ? label : '',
    remote: record.remote === true,
    voices,
  };
}

export async function listConvertVoices(): Promise<ConvertVoices> {
  return parseConvertVoices(await apiJson<unknown>('/convert/voices'));
}
