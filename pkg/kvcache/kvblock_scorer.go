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

package kvcache

import (
	"context"
	"fmt"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache/kvblock"
	"k8s.io/apimachinery/pkg/util/sets"
)

// KVScoringStrategy defines the strategy used to score pods for KV cache block reuse.
type KVScoringStrategy string

const (
	// LongestPrefixMatch Score by longest consecutive match from start.
	LongestPrefixMatch KVScoringStrategy = "LongestPrefix"
)

// KVBlockScorerConfig holds the configuration for the KVBlockScorer.
type KVBlockScorerConfig struct {
	ScoringStrategy KVScoringStrategy
	BackendConfigs  []*KVCacheBackendConfig    `json:"backendConfigs"`
	GroupScoring    *KVCacheGroupScoringConfig `json:"groupScoring,omitempty"`
}

// KVCacheGroupScoringConfig enables group-aware scoring for hybrid attention
// models. Blocks outside SlidingWindowBlockCount require only full-attention
// groups; trailing blocks inside the window require both full-attention and
// sliding-window groups.
type KVCacheGroupScoringConfig struct {
	FullAttentionGroupIDs   []int `json:"fullAttentionGroupIDs,omitempty"`
	SlidingWindowGroupIDs   []int `json:"slidingWindowGroupIDs,omitempty"`
	SlidingWindowBlockCount int   `json:"slidingWindowBlockCount,omitempty"`
}

// DefaultKVBlockScorerConfig returns the default configuration for the KVBlockScorer.
func DefaultKVBlockScorerConfig() *KVBlockScorerConfig {
	return &KVBlockScorerConfig{
		ScoringStrategy: LongestPrefixMatch,
		BackendConfigs:  DefaultKVCacheBackendConfig(),
	}
}

// KVBlockScorer defines the interface for implementing a KV block scoring
// strategy.
type KVBlockScorer interface {
	// Strategy returns the scoring strategy type.
	Strategy() KVScoringStrategy
	// Score scores the blocks based on the scoring strategy.
	// It returns a map of pod names to their scores.
	Score(ctx context.Context, keys []kvblock.BlockHash,
		keyToPods map[kvblock.BlockHash][]kvblock.PodEntry) (map[string]float64, error)
}

// NewKVBlockScorer creates a new KVBlockScorer based on the provided strategy.
func NewKVBlockScorer(config *KVBlockScorerConfig) (KVBlockScorer, error) {
	switch config.ScoringStrategy {
	case LongestPrefixMatch:
		// Build weight map from list of BackendConfigs for efficient lookup
		weightMap := make(map[string]float64)
		for _, medium := range config.BackendConfigs {
			weightMap[medium.Name] = medium.Weight
		}

		return &LongestPrefixScorer{
			MediumWeights: weightMap,
			GroupScoring:  config.GroupScoring,
		}, nil
	default:
		return nil, fmt.Errorf("unsupported scoring strategy: %s", config.ScoringStrategy)
	}
}

// LongestPrefixScorer scores based on longest consecutive block matches count
// starting from block 0.
type LongestPrefixScorer struct {
	// mediumWeights maps medium/device tier names to their scoring weights
	MediumWeights map[string]float64
	GroupScoring  *KVCacheGroupScoringConfig
}

// Strategy returns the strategy type: LongestPrefixMatch.
func (s *LongestPrefixScorer) Strategy() KVScoringStrategy {
	return LongestPrefixMatch
}

// fillMaxWeights populates dst with the maximum weight per podID across all
// device tiers for the given entries. The caller must clear dst before calling.
func fillMaxWeights(dst map[string]float64, entries []kvblock.PodEntry, mediumWeights map[string]float64) {
	for _, entry := range entries {
		weight := 1.0
		if mediumWeights != nil {
			if w, exists := mediumWeights[entry.DeviceTier]; exists {
				weight = w
			}
		}
		if cur, exists := dst[entry.PodIdentifier]; !exists || weight > cur {
			dst[entry.PodIdentifier] = weight
		}
	}
}

type podGroupState struct {
	maxWeight    float64
	hasUngrouped bool
	groups       sets.Set[int]
}

func buildPodGroupStates(entries []kvblock.PodEntry, mediumWeights map[string]float64) map[string]podGroupState {
	states := make(map[string]podGroupState)
	for _, entry := range entries {
		weight := 1.0
		if mediumWeights != nil {
			if w, exists := mediumWeights[entry.DeviceTier]; exists {
				weight = w
			}
		}

		state := states[entry.PodIdentifier]
		if state.maxWeight == 0 || weight > state.maxWeight {
			state.maxWeight = weight
		}
		if entry.HasGroupID {
			if state.groups == nil {
				state.groups = sets.New[int]()
			}
			state.groups.Insert(entry.GroupID)
		} else {
			state.hasUngrouped = true
		}
		states[entry.PodIdentifier] = state
	}
	return states
}

func hasAllGroups(groups, required sets.Set[int]) bool {
	for groupID := range required {
		if !groups.Has(groupID) {
			return false
		}
	}
	return true
}

func (s *LongestPrefixScorer) groupAwareWeights(
	keyIndex, keyCount int,
	entries []kvblock.PodEntry,
) map[string]float64 {
	fullGroups := sets.New(s.GroupScoring.FullAttentionGroupIDs...)
	swaGroups := sets.New(s.GroupScoring.SlidingWindowGroupIDs...)
	requireSWA := s.GroupScoring.SlidingWindowBlockCount > 0 &&
		keyIndex >= keyCount-s.GroupScoring.SlidingWindowBlockCount

	weights := make(map[string]float64)
	for pod, state := range buildPodGroupStates(entries, s.MediumWeights) {
		if state.hasUngrouped {
			weights[pod] = state.maxWeight
			continue
		}
		if len(state.groups) == 0 {
			continue
		}

		fullOK := true
		if len(fullGroups) > 0 {
			fullOK = hasAllGroups(state.groups, fullGroups)
		}
		swaOK := true
		if requireSWA && len(swaGroups) > 0 {
			swaOK = hasAllGroups(state.groups, swaGroups)
		}
		if fullOK && swaOK {
			weights[pod] = state.maxWeight
		}
	}
	return weights
}

func (s *LongestPrefixScorer) weightsForKey(
	keyIndex, keyCount int,
	entries []kvblock.PodEntry,
	scratch map[string]float64,
) map[string]float64 {
	clear(scratch)
	if s.GroupScoring == nil {
		fillMaxWeights(scratch, entries, s.MediumWeights)
		return scratch
	}
	return s.groupAwareWeights(keyIndex, keyCount, entries)
}

// Score implements the longest prefix scoring logic with weighted sum based on BackendConfig.
func (s *LongestPrefixScorer) Score(
	_ context.Context,
	keys []kvblock.BlockHash,
	keyToPods map[kvblock.BlockHash][]kvblock.PodEntry,
) (map[string]float64, error) {
	if len(keys) == 0 {
		return make(map[string]float64), nil
	}

	podScores := make(map[string]float64)

	// Scratch map reused across iterations to avoid per-key allocation.
	curWeights := make(map[string]float64)

	// Build weight index for the first key in a single pass over entries.
	curWeights = s.weightsForKey(0, len(keys), keyToPods[keys[0]], curWeights)

	// activePods tracks pods still in the consecutive prefix chain.
	// Using a plain map and in-place deletion avoids allocating new sets
	// on every iteration.
	activePods := make(map[string]struct{}, len(curWeights))
	for pod, w := range curWeights {
		activePods[pod] = struct{}{}
		podScores[pod] = w
	}

	for i := 1; i < len(keys); i++ {
		if len(activePods) == 0 {
			break
		}

		// Reuse scratch map: clear and refill for current key.
		curWeights = s.weightsForKey(i, len(keys), keyToPods[keys[i]], curWeights)

		// In-place intersection: delete pods from activePods that are not
		// in the current key, and accumulate scores for those that remain.
		for pod := range activePods {
			if w, exists := curWeights[pod]; exists {
				podScores[pod] += w
			} else {
				delete(activePods, pod)
			}
		}
	}

	// Return the map containing the final score for each pod encountered.
	return podScores, nil
}
