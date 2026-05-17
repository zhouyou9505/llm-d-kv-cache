/*
Copyright 2025 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package kvblock

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache/metrics"
	"k8s.io/apimachinery/pkg/util/sets"
)

// IndexConfig holds the configuration for the KV-block index.
// It may configure several backends such as listed within the struct.
// If multiple backends are configured, only the first one will be used.
type IndexConfig struct {
	// InMemoryConfig holds the configuration for the in-memory index.
	InMemoryConfig *InMemoryIndexConfig `json:"inMemoryConfig"`
	// RedisConfig holds the configuration for the Redis index.
	RedisConfig *RedisIndexConfig `json:"redisConfig"`
	// ValkeyConfig holds the configuration for the Valkey index.
	ValkeyConfig *RedisIndexConfig `json:"valkeyConfig"`
	// CostAwareMemoryConfig holds the configuration for the cost-aware memory index.
	CostAwareMemoryConfig *CostAwareMemoryIndexConfig `json:"costAwareMemoryConfig"`

	// EnableMetrics toggles whether admissions/evictions/hits/misses are
	// recorded.
	EnableMetrics bool `json:"enableMetrics"`
	// MetricsLoggingInterval defines the interval at which metrics are logged.
	// If zero, metrics logging is disabled.
	// Requires `EnableMetrics` to be true.
	MetricsLoggingInterval time.Duration `json:"metricsLoggingInterval"`
}

// DefaultIndexConfig returns a default configuration for the KV-block index.
func DefaultIndexConfig() *IndexConfig {
	return &IndexConfig{
		InMemoryConfig: DefaultInMemoryIndexConfig(),
		EnableMetrics:  false,
	}
}

// NewIndex creates a new Index instance.
func NewIndex(ctx context.Context, cfg *IndexConfig) (Index, error) {
	if cfg == nil {
		cfg = DefaultIndexConfig()
	}

	var idx Index
	var err error

	switch {
	case cfg.CostAwareMemoryConfig != nil:
		idx, err = NewCostAwareMemoryIndex(cfg.CostAwareMemoryConfig)
		if err != nil {
			return nil, fmt.Errorf("failed to create cost-aware memory index: %w", err)
		}
	case cfg.ValkeyConfig != nil:
		//nolint:contextcheck // NewValkeyIndex does not accept context parameter
		idx, err = NewValkeyIndex(cfg.ValkeyConfig)
		if err != nil {
			return nil, fmt.Errorf("failed to create Valkey index: %w", err)
		}
	case cfg.RedisConfig != nil:
		//nolint:contextcheck // NewRedisIndex does not accept context parameter
		idx, err = NewRedisIndex(cfg.RedisConfig)
		if err != nil {
			return nil, fmt.Errorf("failed to create Redis index: %w", err)
		}
	case cfg.InMemoryConfig != nil:
		idx, err = NewInMemoryIndex(cfg.InMemoryConfig)
		if err != nil {
			return nil, fmt.Errorf("failed to create in-memory index: %w", err)
		}
	default:
		return nil, fmt.Errorf("no valid index configuration provided")
	}

	// wrap in metrics only if enabled
	if cfg.EnableMetrics {
		idx = NewInstrumentedIndex(idx)
		metrics.Register()
		if cfg.MetricsLoggingInterval > 0 {
			// this is non-blocking
			metrics.StartMetricsLogging(ctx, cfg.MetricsLoggingInterval)
		}
	}

	return idx, nil
}

// Index defines the interface for a backend that manages KV-block
// indexing.
//
// An index backend is a data store that will aggregate possibly the entire
// global KV cache block index, and will be used to retrieve pod-localities
// for a given set of consecutive keys that constitute a prefix-cache hit.
// The hit may not necessarily be on all keys, but of the longest prefix match.
//
// The index backend allows efficient tracking of which vLLM engines hold which
// KV-blocks, on what device tier, and when they were last updated.
//
// Index operations are thread-safe and can be performed concurrently.
type Index interface {
	// Lookup receives a list of keys and a set of pod identifiers,
	// and retrieves the filtered pods associated with those keys.
	// The filtering is done based on the pod identifiers provided.
	// If the podIdentifierSet is empty, all pods are returned.
	//
	// It returns:
	// 1. A map where the keys are those in requestKeys and the values are pod-identifiers.
	// 2. An error if any occurred during the operation.
	Lookup(ctx context.Context, requestKeys []BlockHash, podIdentifierSet sets.Set[string]) (map[BlockHash][]PodEntry, error)
	// Add stores requestKey -> pod entries and (optionally) engineKey -> requestKey
	// mappings. If engineKeys is nil, only requestKey -> pod mappings are created
	// (used for speculative entries where engine keys are not yet known).
	//
	// When engineKeys is non-nil, the backend infers the mapping from the ratio
	// of len(engineKeys) to len(requestKeys). Both lengths derive from the same
	// token count divided by their respective block sizes, so they always divide
	// evenly. Examples with 256 tokens:
	//
	//   1:1   (engine=64, canonical=64)  -> 4 eng, 4 req  -> E0->R0, E1->R1, ...
	//   many:1 (engine=16, canonical=64) -> 16 eng, 4 req -> E0..E3->R0, E4..E7->R1, ...
	//   1:many (engine=128, canonical=64) -> 2 eng, 4 req -> E0->[R0,R1], E1->[R2,R3]
	Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry) error
	// Evict removes a key and its associated pod entries from the index backend.
	// keyType indicates whether the key is an EngineKey (requires engine→request lookup)
	// or a RequestKey (used directly).
	Evict(ctx context.Context, key BlockHash, keyType KeyType, entries []PodEntry) error
	// GetRequestKey returns the requestKey associated with the given engineKey.
	GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error)
	// GetRequestKeyForGroup returns the requestKey associated with the given
	// engineKey in a specific KV cache group. A nil groupID uses legacy
	// ungrouped engine-key mappings.
	GetRequestKeyForGroup(ctx context.Context, engineKey BlockHash, groupID *int) (BlockHash, error)
}

// KeyType indicates whether a key passed to Evict is an engine key or a request key.
type KeyType int

const (
	// EngineKey means the key is an engine-assigned key that must be resolved
	// to a request key via the engineToRequestKeys mapping.
	EngineKey KeyType = iota
	// RequestKey means the key is a request key and can be used directly.
	// This is used for speculative entries that were added without engineKey mapping.
	RequestKey
)

// BlockHash struct represents a unique identifier for a KV-cache block.
type BlockHash uint64

// EmptyBlockHash represents an invalid or uninitialized block hash.
// This serves as the "error value".
const EmptyBlockHash BlockHash = 0

// String returns a string representation of the Key.
func (c BlockHash) String() string {
	return strconv.FormatUint(uint64(c), 10)
}

// PodEntry struct represents a pod entry in the KV-block index.
type PodEntry struct {
	// PodIdentifier is the unique identifier for the pod.
	PodIdentifier string
	// DeviceTier is the tier of the device where the KV-block is stored.
	DeviceTier string
	// GroupID identifies the KV cache group that owns this entry when the
	// inference engine emits group-aware KV events.
	GroupID int
	// HasGroupID indicates whether GroupID was present on the source event.
	HasGroupID bool
	// KVCacheSpecKind classifies the cache group, for example "full_attention"
	// or "sliding_window" for hybrid attention models.
	KVCacheSpecKind string
	// KVCacheSpecSlidingWindow is the token window for sliding-window groups.
	KVCacheSpecSlidingWindow int
	// HasKVCacheSpecSlidingWindow indicates whether KVCacheSpecSlidingWindow
	// was present on the source event.
	HasKVCacheSpecSlidingWindow bool
	// Speculative indicates the entry was added predictively before a KV event confirmed it.
	Speculative bool
}

// String returns a string representation of the PodEntry.
func (e *PodEntry) String() string {
	if e == nil {
		return ""
	}

	tier := e.DeviceTier
	if e.HasGroupID {
		tier += fmt.Sprintf("#group=%d", e.GroupID)
	}
	if e.KVCacheSpecKind != "" {
		tier += "#kind=" + e.KVCacheSpecKind
	}
	if e.HasKVCacheSpecSlidingWindow {
		tier += fmt.Sprintf("#window=%d", e.KVCacheSpecSlidingWindow)
	}

	suffix := ""
	if e.Speculative {
		suffix = "[speculative]"
	}
	return fmt.Sprintf("%s@%s%s", e.PodIdentifier, tier, suffix)
}

// ParsePodEntry decodes the stable string representation used by Redis-like
// backends. It also accepts the legacy "pod@tier[speculative]" form.
func ParsePodEntry(value string) PodEntry {
	pod, tier, ok := strings.Cut(value, "@")
	if !ok {
		return PodEntry{PodIdentifier: value}
	}

	speculative := false
	if idx := strings.Index(tier, "["); idx != -1 {
		speculative = strings.Contains(tier[idx:], "speculative")
		tier = tier[:idx]
	}

	entry := PodEntry{PodIdentifier: pod, Speculative: speculative}
	parts := strings.Split(tier, "#")
	entry.DeviceTier = parts[0]
	for _, part := range parts[1:] {
		key, val, found := strings.Cut(part, "=")
		if !found {
			continue
		}
		switch key {
		case "group":
			groupID, err := strconv.Atoi(val)
			if err == nil {
				entry.GroupID = groupID
				entry.HasGroupID = true
			}
		case "kind":
			entry.KVCacheSpecKind = val
		case "window":
			window, err := strconv.Atoi(val)
			if err == nil {
				entry.KVCacheSpecSlidingWindow = window
				entry.HasKVCacheSpecSlidingWindow = true
			}
		}
	}

	return entry
}

// EngineKeyScope identifies an engine hash within an optional KV cache group.
// vLLM may reuse the same block hash across full-attention and sliding-window
// groups, so group-aware events must not share engine-key mappings.
type EngineKeyScope struct {
	Hash       BlockHash
	GroupID    int
	HasGroupID bool
}

func newEngineKeyScope(hash BlockHash, groupID *int) EngineKeyScope {
	if groupID == nil {
		return EngineKeyScope{Hash: hash}
	}
	return EngineKeyScope{Hash: hash, GroupID: *groupID, HasGroupID: true}
}

func groupIDFromEntry(entry PodEntry) *int {
	if !entry.HasGroupID {
		return nil
	}
	return &entry.GroupID
}

// PodEntryMatchesEviction reports whether an indexed entry should be removed
// by an eviction entry. Remove events do not carry cache-spec metadata, so the
// stable identity is pod, device tier, group scope, and speculative state.
func PodEntryMatchesEviction(indexed, evict PodEntry) bool {
	if indexed.PodIdentifier != evict.PodIdentifier ||
		indexed.DeviceTier != evict.DeviceTier ||
		indexed.Speculative != evict.Speculative ||
		indexed.HasGroupID != evict.HasGroupID {
		return false
	}
	if indexed.HasGroupID && indexed.GroupID != evict.GroupID {
		return false
	}
	return true
}
