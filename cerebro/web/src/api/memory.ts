import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from './client';

export type MemoryTier = 'working' | 'episodic' | 'semantic' | 'procedural';

export interface MemoryEntry {
  id: string;
  tier: MemoryTier;
  content: string;
  domain: string | null;
  tags: string[];
  created_at: string;
  trust_classification: string;
  metadata: Record<string, unknown>;
}

export interface MemoryListResponse {
  items: MemoryEntry[];
  total: number;
  trust_classification: string;
}

export interface MemoryListParams {
  tier?: MemoryTier;
  domain?: string;
  q?: string;
  limit?: number;
}

export async function listMemoryEntries(
  params?: MemoryListParams,
): Promise<MemoryListResponse> {
  const { data } = await apiClient.get<MemoryListResponse>('/memory', {
    params,
    handleErrorLocally: true,
  });
  return data;
}

export async function getMemoryEntry(
  memoryId: string,
  tier?: MemoryTier,
): Promise<MemoryEntry> {
  const { data } = await apiClient.get<MemoryEntry>(
    `/memory/${encodeURIComponent(memoryId)}`,
    {
      params: tier ? { tier } : undefined,
      handleErrorLocally: true,
    },
  );
  return data;
}

export async function deleteMemoryEntry(
  memoryId: string,
  tier?: MemoryTier,
): Promise<void> {
  await apiClient.delete(`/memory/${encodeURIComponent(memoryId)}`, {
    params: tier ? { tier } : undefined,
    handleErrorLocally: true,
  });
}

export function useMemoryEntries(params?: MemoryListParams) {
  return useQuery({
    queryKey: ['memory', params ?? {}],
    queryFn: () => listMemoryEntries(params),
  });
}

export function useMemoryEntry(memoryId: string | null, tier?: MemoryTier) {
  return useQuery({
    queryKey: ['memory', 'detail', tier ?? null, memoryId],
    queryFn: () => getMemoryEntry(memoryId as string, tier),
    enabled: Boolean(memoryId),
  });
}

export interface DeleteMemoryVariables {
  memoryId: string;
  tier?: MemoryTier;
}

export function useDeleteMemoryEntry() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({ memoryId, tier }: DeleteMemoryVariables) =>
      deleteMemoryEntry(memoryId, tier),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['memory'] });
    },
  });
}
