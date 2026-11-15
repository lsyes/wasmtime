;; Core WebAssembly benchmark suite used for LoongArch64 AOT/JIT comparisons.
;;
;; Each kernel is exported separately and takes its iteration count as a
;; parameter so that it can be tuned from the shell without recompiling.  The
;; kernels exercise different parts of the backend: integer ALU/shift/multiply
;; chains, dependent floating-point arithmetic, linear-memory loads/stores, and
;; direct call overhead.
(module
  (memory (export "memory") 512)

  ;; Integer kernel: xorshift64 mixing with a multiply-accumulate dependency
  ;; chain.
  (func (export "int") (param $n i64) (result i64)
    (local $i i64)
    (local $x i64)
    (local $acc i64)
    (local.set $x (i64.const 0x9e3779b97f4a7c15))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_u (local.get $i) (local.get $n)))
        (local.set $x
          (i64.xor (local.get $x) (i64.shl (local.get $x) (i64.const 13))))
        (local.set $x
          (i64.xor (local.get $x) (i64.shr_u (local.get $x) (i64.const 7))))
        (local.set $x
          (i64.xor (local.get $x) (i64.shl (local.get $x) (i64.const 17))))
        (local.set $acc
          (i64.add (local.get $acc)
                   (i64.mul (local.get $x) (i64.const 0x2545f4914f6cdd1d))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc))

  ;; Floating-point kernel: dependent f64 multiply-add and divide chains.
  (func (export "float") (param $n i64) (result f64)
    (local $i i64)
    (local $x f64)
    (local $y f64)
    (local.set $x (f64.const 1.0000001))
    (local.set $y (f64.const 0.0000001))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_u (local.get $i) (local.get $n)))
        (local.set $x
          (f64.add (f64.mul (local.get $x) (f64.const 1.0000000001))
                   (f64.const 0.5)))
        (local.set $y
          (f64.add (local.get $y)
                   (f64.div (local.get $x) (f64.const 3.0))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (f64.add (local.get $x) (local.get $y)))

  ;; Memory kernel: write a strided sequence then read it back and sum.
  (func (export "mem") (param $n i64) (result i64)
    (local $i i64)
    (local $acc i64)
    (local $addr i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_u (local.get $i) (local.get $n)))
        (local.set $addr (i64.shl (local.get $i) (i64.const 2)))
        (i32.store
          (i32.wrap_i64 (local.get $addr))
          (i32.wrap_i64 (i64.xor (local.get $i) (i64.const 0x5a5a5a5a))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.set $i (i64.const 0))
    (block $done2
      (loop $loop2
        (br_if $done2 (i64.ge_u (local.get $i) (local.get $n)))
        (local.set $addr (i64.shl (local.get $i) (i64.const 2)))
        (local.set $acc
          (i64.add (local.get $acc)
                   (i64.extend_i32_u (i32.load (i32.wrap_i64 (local.get $addr))))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop2)))
    (local.get $acc))

  ;; Call kernel: recursive fibonacci to measure direct call overhead.
  (func $fib (param $n i32) (result i32)
    (if (result i32) (i32.lt_s (local.get $n) (i32.const 2))
      (then (local.get $n))
      (else
        (i32.add
          (call $fib (i32.sub (local.get $n) (i32.const 1)))
          (call $fib (i32.sub (local.get $n) (i32.const 2)))))))

  (func (export "calls") (param $n i32) (result i32)
    (call $fib (local.get $n)))

  ;; Empty kernel, used to measure process/startup overhead.
  (func (export "empty") (result i32)
    (i32.const 0))
)
