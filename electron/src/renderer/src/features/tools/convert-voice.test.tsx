import { clearConversion } from './conversion-state';
import { cleanup, fireEvent, render, screen, act } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { afterEach, expect, it, vi } from 'vitest';
const mock = vi.hoisted(() => ({
  queryError: false,
  retry: vi.fn(),
  convert: vi.fn(),
  ready: true,
  cloning: true as boolean | null,
  rvc: undefined as
    | undefined
    | {
        target: string;
        remote: boolean;
        voices: { profileId: string; model: string; available: boolean }[];
      },
}));
vi.mock('@/hooks/use-engines', () => ({
  useEngines: () => ({
    isError: mock.queryError,
    error: new Error('Engine query failed'),
    retry: mock.retry,
    data: mock.queryError ? undefined : {},
    activeTtsReady: mock.ready,
    activeTts: { supports_cloning: mock.cloning },
  }),
}));
vi.mock('@tanstack/react-router', () => ({
  Link: ({ children }: { children: React.ReactNode }) => <a>{children}</a>,
}));
vi.mock('@/lib/api/convert', () => ({ convertSpeech: mock.convert }));
vi.mock('@/hooks/use-convert-voices', () => ({
  useConvertVoices: () => ({ data: mock.rvc }),
}));
vi.mock('@/hooks/use-recording', () => ({
  useRecording: () => ({ isRecording: false, isStarting: false, isCleaning: false }),
}));
vi.mock('@/hooks/use-profiles', () => ({
  useProfiles: () => ({
    data: [
      { id: 'a', name: 'Alpha', kind: 'clone', ref_audio_path: 'a.wav' },
      { id: 'b', name: 'Beta', kind: 'clone', ref_audio_path: 'b.wav' },
    ],
  }),
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, values?: Record<string, string>) =>
      values?.target ? `${key}@${values.target}` : key,
  }),
}));
vi.mock('@/components/waveform-player', () => ({
  WaveformPlayer: ({ src, source }: { src: string; source: string }) => (
    <div data-testid={source}>{src}</div>
  ),
}));
import { ConvertVoice } from './convert-voice';
afterEach(() => {
  cleanup();
  clearConversion();
  mock.queryError = false;
  mock.ready = true;
  mock.cloning = true;
  mock.rvc = undefined;
  vi.clearAllMocks();
});
function mount() {
  const view = render(
    <QueryClientProvider client={new QueryClient()}>
      <ConvertVoice />
    </QueryClientProvider>,
  );
  const upload = (name = 'source.wav') =>
    fireEvent.change(screen.getByLabelText('convert.source_kicker', { selector: 'input' }), {
      target: { files: [new File(['source audio'], name, { type: 'audio/wav' })] },
    });
  return { ...view, upload };
}
it('requires source and target, posts independent inputs and plays returned audio', async () => {
  mock.convert.mockResolvedValue({ id: 'x', audio_url: '/audio/x.wav', text: 'Recognized source' });
  const { upload } = mount();
  const button = screen.getByRole('button', { name: 'convert.convert' });
  expect(button).toBeDisabled();
  upload();
  expect(button).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  fireEvent.click(button);
  expect(await screen.findByTestId('convert-result')).toHaveTextContent('/api/audio/x.wav');
  expect(mock.convert).toHaveBeenCalledWith(
    expect.any(File),
    'a',
    true,
    expect.any(AbortSignal),
    'asr',
  );
  expect(screen.getByText('Recognized source')).toBeInTheDocument();
});
it('cancels obsolete conversion and ignores a late response after source changes', async () => {
  let finish!: (value: unknown) => void;
  mock.convert.mockImplementation(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  const { upload } = mount();
  upload();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  fireEvent.click(screen.getByRole('button', { name: 'convert.convert' }));
  const signal = mock.convert.mock.calls[0][3];
  upload('replacement.wav');
  expect(signal.aborted).toBe(true);
  await act(async () => finish({ audio_url: '/audio/stale.wav', text: 'obsolete' }));
  expect(screen.queryByTestId('convert-result')).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeEnabled();
});

it('retains source and target when returning from model settings', () => {
  const first = mount();
  first.upload();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  first.unmount();
  mount();
  expect(screen.getByRole('button', { name: 'Alpha' })).toHaveAttribute('aria-pressed', 'true');
  expect(screen.getByRole('button', { name: 'source.wav' })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeEnabled();
});

it.each([false, null])(
  'blocks conversion for unsupported or unknown cloning capability (%s)',
  (capability) => {
    mock.cloning = capability;
    const { upload } = mount();
    upload();
    fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
    const button = screen.getByRole('button', { name: 'convert.convert' });
    expect(button).toBeDisabled();
    expect(screen.getByText('convert.cloning_required')).toBeInTheDocument();
    fireEvent.click(button);
    expect(mock.convert).not.toHaveBeenCalled();
  },
);
it('rechecks engine capability when returning from settings without losing inputs', () => {
  const first = mount();
  first.upload();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  first.unmount();
  mock.cloning = false;
  const second = mount();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeDisabled();
  second.unmount();
  mock.cloning = true;
  mock.ready = false;
  const third = mount();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeDisabled();
  third.unmount();
  mock.ready = true;
  mount();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'source.wav' })).toBeInTheDocument();
});

it('offers retry instead of model guidance when engine lookup fails', () => {
  mock.queryError = true;
  mock.ready = false;
  const { upload } = mount();
  upload();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeDisabled();
  expect(screen.queryByText('convert.cloning_required')).not.toBeInTheDocument();
  expect(screen.getByText('Engine query failed')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'common.retry' }));
  expect(mock.retry).toHaveBeenCalledOnce();
});

const LINKED = {
  target: 'MAINGEAR',
  remote: true,
  voices: [
    { profileId: 'a', model: 'nb-q-y12', available: true },
    { profileId: 'b', model: 'nb-q-y3', available: false },
  ],
};

it('keeps delivery by default for a voice whose RVC model is available', async () => {
  mock.rvc = LINKED;
  // RVC runs on the worker, so a local engine without cloning does not block it.
  mock.cloning = false;
  mock.convert.mockResolvedValue({ id: 'x', audio_url: '/audio/x.wav', text: '' });
  const { upload } = mount();
  upload();
  fireEvent.click(screen.getByRole('button', { name: /Alpha/ }));
  const keep = screen.getByRole('switch', { name: 'convert.keep_delivery' });
  expect(keep).toBeChecked();
  expect(keep).not.toHaveAttribute('aria-disabled', 'true');
  expect(screen.getByText('convert.keep_delivery_hint@MAINGEAR')).toBeInTheDocument();
  expect(screen.queryByText('convert.cloning_required')).not.toBeInTheDocument();
  // The take already has the source's length: no duration stretch to offer.
  expect(screen.queryByText('convert.match_duration')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'convert.convert' }));
  expect(await screen.findByTestId('convert-result')).toHaveTextContent('/api/audio/x.wav');
  expect(mock.convert).toHaveBeenCalledWith(
    expect.any(File),
    'a',
    true,
    expect.any(AbortSignal),
    'rvc',
  );
  // An RVC take has no transcript, so "What it heard" stays hidden.
  expect(screen.queryByText(/convert\.transcript/)).not.toBeInTheDocument();
});

it('re-reads the words when the user turns Keep my delivery off', () => {
  mock.rvc = LINKED;
  mock.convert.mockResolvedValue({ id: 'x', audio_url: '/audio/x.wav', text: 'heard' });
  const { upload } = mount();
  upload();
  fireEvent.click(screen.getByRole('button', { name: /Alpha/ }));
  fireEvent.click(screen.getByRole('switch', { name: 'convert.keep_delivery' }));
  expect(screen.getByRole('switch', { name: 'convert.keep_delivery' })).not.toBeChecked();
  expect(screen.getByText('convert.match_duration')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'convert.convert' }));
  expect(mock.convert.mock.calls[0][4]).toBe('asr');
});

it('turns the default back on when another available voice is picked', () => {
  mock.rvc = {
    ...LINKED,
    voices: [
      { profileId: 'a', model: 'nb-q-y12', available: true },
      { profileId: 'b', model: 'nb-q-y11', available: true },
    ],
  };
  mount();
  fireEvent.click(screen.getByRole('button', { name: /Alpha/ }));
  fireEvent.click(screen.getByRole('switch', { name: 'convert.keep_delivery' }));
  fireEvent.click(screen.getByRole('button', { name: /Beta/ }));
  expect(screen.getByRole('switch', { name: 'convert.keep_delivery' })).toBeChecked();
});

it('shows a linked voice whose model is not on the worker yet as model training', () => {
  mock.rvc = LINKED;
  mock.convert.mockResolvedValue({ id: 'x', audio_url: '/audio/x.wav', text: 'heard' });
  const { upload } = mount();
  upload();
  const beta = screen.getByRole('button', { name: /Beta/ });
  expect(beta).toHaveTextContent('convert.model_training');
  expect(screen.getByRole('button', { name: /Alpha/ })).toHaveTextContent('convert.keeps_delivery');
  fireEvent.click(beta);
  const keep = screen.getByRole('switch', { name: 'convert.keep_delivery' });
  expect(keep).toHaveAttribute('aria-disabled', 'true');
  expect(keep).not.toBeChecked();
  expect(screen.getByText('convert.keep_delivery_training@MAINGEAR')).toBeInTheDocument();
  // Still convertible by re-reading the words while the model trains.
  fireEvent.click(screen.getByRole('button', { name: 'convert.convert' }));
  expect(mock.convert.mock.calls[0][4]).toBe('asr');
});

it('asks for a GPU worker when Convert would run on this machine', () => {
  mock.rvc = { ...LINKED, remote: false, voices: [{ ...LINKED.voices[0], available: false }] };
  mock.cloning = false;
  const { upload } = mount();
  upload();
  fireEvent.click(screen.getByRole('button', { name: /Alpha/ }));
  expect(screen.getByRole('switch', { name: 'convert.keep_delivery' })).toHaveAttribute(
    'aria-disabled',
    'true',
  );
  expect(screen.getByText('convert.keep_delivery_needs_worker')).toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'convert.convert' })).toBeDisabled();
  expect(screen.getByText('convert.cloning_required')).toBeInTheDocument();
});

it('explains why a voice without a model re-reads the words', () => {
  mock.rvc = { target: 'MAINGEAR', remote: true, voices: [] };
  mount();
  fireEvent.click(screen.getByRole('button', { name: 'Alpha' }));
  expect(screen.getByRole('switch', { name: 'convert.keep_delivery' })).toHaveAttribute(
    'aria-disabled',
    'true',
  );
  expect(screen.getByText('convert.keep_delivery_no_model')).toBeInTheDocument();
});
