import { useTranslation } from 'react-i18next';
import { Switch } from '@/components/ui/switch';
import type { ConvertVoiceLink, ConvertVoices } from '@/lib/api/convert';

/**
 * Whether the selected voice can keep the speaker's delivery right now, and
 * why not when it cannot. `ready` is the only state where RVC can run.
 */
export type KeepDeliveryState = 'ready' | 'training' | 'needs_worker' | 'no_model';

export function keepDeliveryState(
  link: ConvertVoiceLink | undefined,
  voices: ConvertVoices | undefined,
): KeepDeliveryState {
  if (!link) return 'no_model';
  if (link.available) return 'ready';
  return voices?.remote ? 'training' : 'needs_worker';
}

/** The tag a voice row carries when it has an RVC model linked. */
export function KeepDeliveryTag({ link }: { link: ConvertVoiceLink | undefined }) {
  const { t } = useTranslation();
  if (!link) return null;
  return (
    <span className="ml-auto text-xs font-normal text-muted-foreground">
      {link.available ? t('convert.keeps_delivery') : t('convert.model_training')}
    </span>
  );
}

/**
 * "Keep my delivery (RVC)": on, the take keeps the source's timing, pitch
 * contour and emotion and only the voice changes; off (or unavailable), Convert
 * re-reads the recognized words in the target voice.
 */
export function KeepDeliverySwitch({
  state,
  checked,
  target,
  onCheckedChange,
}: {
  state: KeepDeliveryState;
  checked: boolean;
  target: string;
  onCheckedChange: (value: boolean) => void;
}) {
  const { t } = useTranslation();
  const hint = {
    ready: t('convert.keep_delivery_hint', { target }),
    training: t('convert.keep_delivery_training', { target }),
    needs_worker: t('convert.keep_delivery_needs_worker'),
    no_model: t('convert.keep_delivery_no_model'),
  }[state];
  return (
    <div className="space-y-1">
      <label className="flex items-center gap-3 text-sm">
        <Switch checked={checked} disabled={state !== 'ready'} onCheckedChange={onCheckedChange} />
        {t('convert.keep_delivery')}
      </label>
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  );
}
