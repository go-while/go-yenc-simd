//go:build goexperiment.simd && amd64.v3

package yencsimd

// The compiler emits a single POPCNT on this baseline.
const scalarPopcnt = true
