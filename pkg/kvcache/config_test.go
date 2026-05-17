/*
Copyright 2026 The llm-d Authors.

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
	"encoding/json"
	"testing"

	"github.com/llm-d/llm-d-kv-cache/pkg/kvcache/kvblock"
	"github.com/stretchr/testify/require"
)

type configTestTokenProcessor struct{}

func (configTestTokenProcessor) TokensToKVBlockKeys(
	_ kvblock.BlockHash, _ []uint32, _ string, _ []*kvblock.BlockExtraFeatures,
) ([]kvblock.BlockHash, error) {
	return nil, nil
}

func TestNewKVCacheIndexerAcceptsJSONGroupScoringConfig(t *testing.T) {
	var config Config
	require.NoError(t, json.Unmarshal([]byte(`{
		"kvCacheGroupScoring": {
			"fullAttentionGroupIDs": [0],
			"slidingWindowGroupIDs": [1],
			"slidingWindowBlockCount": 8
		}
	}`), &config))

	indexer, err := NewKVCacheIndexer(context.Background(), &config, configTestTokenProcessor{})
	require.NoError(t, err)

	traced, ok := indexer.kvBlockScorer.(*tracedScorer)
	require.True(t, ok)
	scorer, ok := traced.next.(*LongestPrefixScorer)
	require.True(t, ok)
	require.Equal(t, &KVCacheGroupScoringConfig{
		FullAttentionGroupIDs:   []int{0},
		SlidingWindowGroupIDs:   []int{1},
		SlidingWindowBlockCount: 8,
	}, scorer.GroupScoring)
}

func (configTestTokenProcessor) BlockSize() int {
	return 16
}

func TestNewKVCacheIndexerWiresGroupScoringConfig(t *testing.T) {
	config, err := NewDefaultConfig()
	require.NoError(t, err)

	config.GroupScoring = &KVCacheGroupScoringConfig{
		FullAttentionGroupIDs:   []int{0},
		SlidingWindowGroupIDs:   []int{1},
		SlidingWindowBlockCount: 8,
	}

	indexer, err := NewKVCacheIndexer(context.Background(), config, configTestTokenProcessor{})
	require.NoError(t, err)

	traced, ok := indexer.kvBlockScorer.(*tracedScorer)
	require.True(t, ok)
	scorer, ok := traced.next.(*LongestPrefixScorer)
	require.True(t, ok)
	require.Equal(t, config.GroupScoring, scorer.GroupScoring)
}
