//go:build goexperiment.simd && !amd64.v2

package yencsimd

// Keep the vector count on the v1 baseline.
const scalarPopcnt = false
const countTableSize = 1 << 16
