import Mathlib

/-! # The checking engine (definitions only)

Every quantity is enclosed as `S * v = (digit₀ - H) * 1 + Σ (digit_{k+1} - H) * ξ_k ± r`, `ξ_k ∈ [-1,1]`, where the digits
belong to one natural number in base `X = 2 * H`. A whole layer is then a few big multiplications, which Lean's kernel does
with GMP. Definitions use recursors directly because the kernel evaluates them several times faster. Failing checks return
`bot` in continuation style; `α` is `Bool` for yes/no questions and `ℕ` when a leaf reports the volume it gives up. -/

namespace PR

/-- `if` on a Boolean, by the recursor -/
@[reducible] noncomputable def bif' {α : Type} (b : Bool) (t f : α) : α := @Bool.rec (fun _ => α) f t b

/-- the packed number with all `n` digits equal to `H` (the zero form) -/
noncomputable def off (X H : ℕ) (n : ℕ) : ℕ := @Nat.rec (fun _ => ℕ) 0 (fun _ ih => H + X * ih) n

/-- sum of the distances of `n` digits from `H` -/
noncomputable def radD (X H : ℕ) (n : ℕ) : ℕ → ℕ :=
  @Nat.rec (fun _ => ℕ → ℕ) (fun _ => 0) (fun _ ih a => Nat.add (Nat.add (Nat.sub (Nat.mod a X) H) (Nat.sub H (Nat.mod a X))) (ih (Nat.div a X))) n

/-- multiply all digits (relative to `H`) by `l / 256`, rounding down -/
noncomputable def scaleD (X H l : ℕ) (n : ℕ) : ℕ → ℕ :=
  @Nat.rec (fun _ => ℕ → ℕ) (fun _ => 0)
    (fun _ ih a => Nat.add (Nat.div (Nat.add (Nat.mul l (Nat.mod a X)) (Nat.mul (Nat.sub 256 l) H)) 256) (Nat.mul X (ih (Nat.div a X)))) n

/-- `Σ aⱼ * colⱼ` over the first components of a list of enclosures -/
noncomputable def dotA (l : List (ℕ × ℕ)) : List ℕ → ℕ → ℕ :=
  @List.rec (ℕ × ℕ) (fun _ => List ℕ → ℕ → ℕ) (fun _ acc => acc)
    (fun p _ ih m acc => @List.rec ℕ (fun _ => ℕ) acc (fun c cs _ => ih cs (Nat.add acc (Nat.mul p.1 c))) m) l

/-- `Σ rⱼ * colⱼ` over the radii -/
noncomputable def dotR (l : List (ℕ × ℕ)) : List ℕ → ℕ → ℕ :=
  @List.rec (ℕ × ℕ) (fun _ => List ℕ → ℕ → ℕ) (fun _ acc => acc)
    (fun p _ ih m acc => @List.rec ℕ (fun _ => ℕ) acc (fun c cs _ => ih cs (Nat.add acc (Nat.mul p.2 c))) m) l

noncomputable def sumA (l : List (ℕ × ℕ)) : ℕ → ℕ :=
  @List.rec (ℕ × ℕ) (fun _ => ℕ → ℕ) (fun acc => acc) (fun p _ ih acc => ih (Nat.add acc p.1)) l

/-- a layer prepared for the engine -/
structure PLayer where
  cols : List ℕ    -- packed columns of `w + Hw`
  acols : List ℕ   -- packed columns of `|w|`
  C : List ℕ       -- one constant for each output
  Hw : ℕ           -- offset of the weights
  K : ℕ            -- common constant to subtract
  Wm : ℕ           -- `w + Hw ≤ Wm`
  rho : ℕ          -- rounding error that does not depend on the inputs
  M : ℕ            -- bound for the inputs of the *next* layer
  kn : ℕ           -- `2 n + 2` for the `n` inputs of the next layer (its rounding error per unit of size)

/-- cut the packed sums into the outputs -/
noncomputable def outs (Z K2 rho : ℕ) (C : List ℕ) : ℕ → ℕ → List (ℕ × ℕ) :=
  @List.rec ℕ (fun _ => ℕ → ℕ → List (ℕ × ℕ)) (fun _ _ => [])
    (fun c _ ih s r => (Nat.sub (Nat.add (Nat.mod s Z) c) K2, Nat.add (Nat.mod r Z) rho) :: ih (Nat.div s Z) (Nat.div r Z)) C

/-- one linear layer -/
noncomputable def linK {α : Type} (bot : α) (Z : ℕ) (L : PLayer) (l : List (ℕ × ℕ)) (k : List (ℕ × ℕ) → α) : α :=
  bif' (Nat.ble (Nat.succ (Nat.mul (sumA l 0) L.Wm)) Z && Nat.ble (Nat.succ (sumR0 l L)) Z)
    (k (outs Z (Nat.add (Nat.mul L.Hw (sumA l 0)) L.K) L.rho L.C (dotA l L.cols 0) (dotR l L.acols 0))) bot
where
  /-- bound for the packed radii: every `|w| ≤ Wm` -/
  sumR0 (l : List (ℕ × ℕ)) (L : PLayer) : ℕ := Nat.mul (@List.rec (ℕ × ℕ) (fun _ => ℕ) 0 (fun p _ ih => Nat.add p.2 ih) l) L.Wm

/-- allowance for the rounding that a number of size at most `U` causes in the next layer: `U kn / 2^23`, rounded up -/
noncomputable def infl (kn U : ℕ) : ℕ := Nat.succ (Nat.div (Nat.mul U kn) 8388608)

/-- ReLU of one enclosure. `n` = number of digits, `Off = off X H n`, `M` = bound that the result must respect. -/
noncomputable def reluK {α : Type} (bot : α) (X H n Off M kn a r : ℕ) (k : ℕ → ℕ → α) : α :=
  (fun c R => -- c = digit 0 (offset), R = total radius
    bif' (Nat.ble (Nat.add H R) c)
      (bif' (Nat.ble (Nat.add c R) (Nat.add H M)) (k a (Nat.add r (infl kn (Nat.sub (Nat.add c R) H)))) bot)
      (bif' (Nat.ble (Nat.add c R) H) (k Off 0)
        (bif' (Nat.ble (Nat.add c R) (Nat.add H M) && Nat.ble (Nat.add H R) (Nat.add c M))
          ((fun U V => -- U = upper bound, V = - lower bound
            (fun l => (fun m => k (Nat.add (scaleD X H l n a) m) (Nat.add (Nat.add (Nat.succ (Nat.div (Nat.mul l r) 256)) (Nat.add m n)) (infl kn U)))
              (Nat.succ (Nat.div (Nat.mul (Nat.sub 256 l) U) 512)))
            (Nat.div (Nat.mul 256 U) (Nat.add U V)))
            (Nat.sub (Nat.add c R) H) (Nat.sub (Nat.add H R) c))
          bot)))
    (Nat.mod a X) (Nat.add (radD X H (Nat.pred n) (Nat.div a X)) r)

noncomputable def reluAll {α : Type} (bot : α) (X H n Off M kn : ℕ) (l : List (ℕ × ℕ)) : (List (ℕ × ℕ) → α) → α :=
  @List.rec (ℕ × ℕ) (fun _ => (List (ℕ × ℕ) → α) → α) (fun k => k [])
    (fun p _ ih k => reluK bot X H n Off M kn p.1 p.2 fun a r => ih fun t => k ((a, r) :: t)) l

/-- the whole network: ReLU after every layer but the last -/
noncomputable def netK {α : Type} (bot : α) (X H n Off Z : ℕ) (N : List PLayer) : List (ℕ × ℕ) → (List (ℕ × ℕ) → α) → α :=
  @List.rec PLayer (fun _ => List (ℕ × ℕ) → (List (ℕ × ℕ) → α) → α) (fun l k => k l)
    (fun L Ls ih l k => linK bot Z L l fun o => @List.rec PLayer (fun _ => α) (k o) (fun _ _ _ => reluAll bot X H n Off L.M L.kn o fun o' => ih o' k) Ls) N

end PR
