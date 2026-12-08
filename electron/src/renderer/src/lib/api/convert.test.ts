import { expect, it, vi } from 'vitest';
const mock = vi.hoisted(() => ({ json: vi.fn() }));
vi.mock('./client', () => ({ apiJson: mock.json }));
vi.mock('@/lib/i18n-text', () => ({ tr: (key: string) => key }));
import { convertSpeech, listConvertVoices, parseConvertVoices } from './convert';
import { acquireSynthesis } from '@/lib/synthesis-lock';
it('shares synthesis admission, sends multipart contract and releases on failure', async () => {
  const file = new File(['audio'], 'source.wav');
  const signal = new AbortController().signal;
  const release = acquireSynthesis()!;
  await expect(convertSpeech(file, 'a', false, signal)).rejects.toThrow('generation_in_progress');
  expect(mock.json).not.toHaveBeenCalled();
  release();
  mock.json.mockRejectedValue(new Error('fixture failure'));
  await expect(convertSpeech(file, 'a', false, signal)).rejects.toThrow('fixture failure');
  const [path, init] = mock.json.mock.calls[0];
  expect(path).toBe('/convert');
  expect(init.body.get('audio').name).toBe('source.wav');
  expect(init.body.get('profile_id')).toBe('a');
  expect(init.body.get('match_duration')).toBe('0');
  expect(init.body.get('mode')).toBe('asr');
  const freed = acquireSynthesis();
  expect(freed).not.toBeNull();
  freed?.();
});

it('sends the delivery-keeping mode when asked', async () => {
  mock.json.mockReset();
  mock.json.mockResolvedValue({ id: 'x', audio_url: '/audio/x.wav', text: '' });
  await convertSpeech(new File(['audio'], 'a.wav'), 'a', true, new AbortController().signal, 'rvc');
  expect(mock.json.mock.calls[0][1].body.get('mode')).toBe('rvc');
});

it('reads linked voices and drops malformed entries', async () => {
  mock.json.mockReset();
  mock.json.mockResolvedValue({
    target: 'MAINGEAR',
    remote: true,
    voices: [
      { profile_id: 'a', model: 'nb-q-y12', pitch: -0.9, available: true },
      { profile_id: 'b', model: 'nb-q-y3', available: 'yes' },
      { profile_id: '', model: 'x', available: true },
      { profile_id: 'c' },
      'junk',
    ],
  });
  await expect(listConvertVoices()).resolves.toEqual({
    target: 'MAINGEAR',
    remote: true,
    voices: [
      { profileId: 'a', model: 'nb-q-y12', available: true },
      { profileId: 'b', model: 'nb-q-y3', available: false },
    ],
  });
  expect(mock.json.mock.calls[0][0]).toBe('/convert/voices');
});

it.each([null, [], 'x', { voices: 'nope', remote: 'true' }])(
  'reads a malformed payload as no voice keeping delivery (%j)',
  (raw) => {
    expect(parseConvertVoices(raw)).toEqual({ target: '', remote: false, voices: [] });
  },
);
