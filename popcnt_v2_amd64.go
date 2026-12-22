//go:build goexperiment.simd && amd64.v2

package yencsimd

// The compiler emits a single POPCNT on this baseline.
const scalarPopcnt = true
const countTableSize = 0
