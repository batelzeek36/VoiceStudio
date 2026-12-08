import { Store } from '@tanstack/store';
import { useStore } from '@tanstack/react-store';
import type { ConvertResult } from '@/lib/api/convert';
type Conversion = {
  file: File | null;
  voice: string;
  search: string;
  match: boolean;
  /**
   * Keep my delivery (RVC), as the user last set it for the selected voice;
   * null follows the default (on whenever that voice's model is available).
   */
  keep: boolean | null;
  result: ConvertResult | null;
};
const empty = (): Conversion => ({
  file: null,
  voice: '',
  search: '',
  match: true,
  keep: null,
  result: null,
});
const conversion = new Store<Conversion>(empty());
export const useConversion = () => useStore(conversion);
export function setConversion<K extends keyof Conversion>(key: K, value: Conversion[K]) {
  conversion.setState((current) => ({ ...current, [key]: value }));
}
export const clearConversion = () => conversion.setState(empty);
