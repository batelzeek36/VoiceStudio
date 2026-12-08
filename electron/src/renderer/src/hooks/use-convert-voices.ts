import { useQuery, type UseQueryResult } from '@tanstack/react-query';
import { listConvertVoices, type ConvertVoices } from '@/lib/api/convert';
import { queryKeys } from '@/lib/query';
import { useBackendStatus } from './use-backend-status';

/** Short: a model that finishes training or a worker that connects shows up soon. */
const CONVERT_VOICES_STALE_MS = 15_000;

/** Which voices can keep the speaker's delivery (RVC) on the current Convert target. */
export function useConvertVoices(): UseQueryResult<ConvertVoices> {
  const status = useBackendStatus();
  return useQuery({
    queryKey: queryKeys.convertVoices,
    queryFn: listConvertVoices,
    staleTime: CONVERT_VOICES_STALE_MS,
    enabled: status.stage === 'ready',
  });
}
