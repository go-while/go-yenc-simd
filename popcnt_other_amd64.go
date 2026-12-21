//go:build goexperiment.simd && !amd64.v3

package yencsimd

// Keep the vector count on the lower baselines.
const scalarPopcnt = false
