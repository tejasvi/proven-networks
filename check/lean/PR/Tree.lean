import PR.Claim
import PR.Strip

/-! # Boxes, trees of boxes, and the two final statements

`tree_all`: the claim holds everywhere in the box. `tree_volume`: the claim fails on at most a stated share of its volume.
Both speak about every possible machine evaluation of the network (`MNet`), exact evaluation included. -/

open MeasureTheory

namespace PR

/-- everything that is fixed for one network and one program -/
structure Setup where
  H : ℕ
  Off : ℕ
  Z : ℕ
  S0 : ℕ
  Min : ℕ
  r0 : ℕ            -- rounding of the inputs and the rounding they cause in the first layer
  Sout : ℕ
  d : ℕ
  pows : List ℕ
  layers : List PLayer
  claim : Cl

abbrev Setup.X (P : Setup) : ℕ := Nat.mul 2 P.H

/-- a box: for each input the centre (plus `H`) and the half-width, in units of `1 / S0` -/
abbrev IBox := List (ℕ × ℕ)

noncomputable def mkIns (base r : ℕ) (b : IBox) : List ℕ → List (ℕ × ℕ) :=
  @List.rec (ℕ × ℕ) (fun _ => List ℕ → List (ℕ × ℕ)) (fun _ => [])
    (fun p _ ih m => @List.rec ℕ (fun _ => List (ℕ × ℕ)) [] (fun q qs _ => (Nat.add (Nat.add base p.1) (Nat.mul p.2 q), r) :: ih qs) m) b

noncomputable def boxOK (H Min : ℕ) (b : IBox) : Bool :=
  @List.rec (ℕ × ℕ) (fun _ => Bool) true
    (fun p _ ih => bif' (Nat.ble (Nat.add p.1 p.2) (Nat.add H Min) && (Nat.ble (Nat.add H p.2) (Nat.add p.1 Min) && Nat.ble 1 p.2)) ih false) b

noncomputable def envOf (S : ℕ) (l : List (ℕ × ℕ)) (tail : List (ℕ × ℕ × ℕ)) : List (ℕ × ℕ × ℕ) :=
  @List.rec (ℕ × ℕ) (fun _ => List (ℕ × ℕ × ℕ)) tail (fun p _ ih => (p.1, p.2, S) :: ih) l

noncomputable def leafK {α : Type} (bot : α) (P : Setup) (b : IBox) (k : List (ℕ × ℕ × ℕ) → α) : α :=
  bif' (boxOK P.H P.Min b)
    (netK bot P.X P.H (Nat.succ P.d) P.Off P.Z P.layers (mkIns (Nat.sub P.Off P.H) P.r0 b P.pows) fun o =>
      k (envOf P.S0 (mkIns (Nat.sub P.Off P.H) P.r0 b P.pows) (envOf P.Sout o []))) bot

noncomputable def leafR (P : Setup) (i : ℕ) (b : IBox) : Res := leafK Res.bad P b fun env => clR P.X P.H (Nat.succ P.d) P.Off env (Nat.succ i) P.claim
noncomputable def leafB (P : Setup) (b : IBox) : Bool := leafK false P b fun env => clB P.X P.H (Nat.succ P.d) P.Off env P.claim

/-- distance of a digit from `H` -/
noncomputable def dist0 (H p : ℕ) : ℕ := Nat.add (Nat.sub p H) (Nat.sub H p)

/-- share of the box taken by one strip, in units of `2^-20` (rounded up) -/
noncomputable def stripShare (X H d : ℕ) (s : Strip) : ℕ :=
  bif' (Nat.ble 1 s.i && Nat.ble s.i d)
    ((fun g li => bif' (Nat.beq (Nat.mul s.κ g) 0) 1048576
      (Nat.succ (Nat.div (Nat.mul 1048576 (Nat.add (Nat.add (Nat.mul 4 (Nat.sub (Nat.add s.ρ H) (Nat.mod s.l X))) (Nat.mul 4 (Nat.mul s.κ s.r)))
        (Nat.add (Nat.mul 3 li) (radD X H d (Nat.div s.l X))))) (Nat.mul 8 (Nat.mul s.κ g)))))
      (dist0 H (digit X s.i s.a)) (dist0 H (digit X s.i s.l))) 1048576

noncomputable def sharesOf (X H d : ℕ) (l : List Strip) : ℕ := @List.rec Strip (fun _ => ℕ) 0 (fun s _ ih => Nat.add (stripShare X H d s) ih) l

/-- share of the box given up, in units of `2^-20` (rounded up) -/
noncomputable def frac (X H d : ℕ) (r : Res) : ℕ :=
  @Res.rec (fun _ => ℕ) 1048576 0 (fun l => (fun t => bif' (Nat.ble 1048576 t) 1048576 t) (sharesOf X H d l)) r

inductive Tr
  | leaf (i : ℕ)
  | node (i : ℕ) (l r : Tr)

/-- cut a box in the middle along axis `i` -/
noncomputable def splitK {α : Type} (bot : α) (i : ℕ) (b : IBox) (k : IBox → IBox → α) : α :=
  (fun p => bif' (Nat.beq (Nat.mul 2 (Nat.div p.2 2)) p.2 && (Nat.ble (Nat.div p.2 2) p.1 && Nat.ble (Nat.succ i) b.length))
    (k (b.set i (Nat.sub p.1 (Nat.div p.2 2), Nat.div p.2 2)) (b.set i (Nat.add p.1 (Nat.div p.2 2), Nat.div p.2 2))) bot) (b.getD i (0, 0))

noncomputable def treeB (P : Setup) (t : Tr) : IBox → Bool :=
  @Tr.rec (fun _ => IBox → Bool) (fun _ b => leafB P b) (fun i _ _ il ir b => splitK false i b fun bl br => bif' (il bl) (ir br) false) t

/-- volume given up in the tree, in units of `2^-(20+T)` of the box -/
noncomputable def treeN (P : Setup) (t : Tr) : ℕ → IBox → ℕ :=
  @Tr.rec (fun _ => ℕ → IBox → ℕ) (fun i T b => Nat.mul (frac P.X P.H P.d (leafR P i b)) (Nat.pow 2 T))
    (fun i _ _ il ir T => @Nat.rec (fun _ => IBox → ℕ) (fun _ => 1048576)
      (fun T' _ b => splitK (Nat.mul 1048576 (Nat.pow 2 (Nat.succ T'))) i b fun bl br => Nat.add (il T' bl) (ir T' br)) T) t

/-! ## soundness -/

/-- centre and half-widths of a box as real numbers -/
noncomputable def cR (H S0 d : ℕ) (b : IBox) : Fin d → ℝ := fun k => (((b.getD k (0, 0)).1 : ℝ) - H) / S0
noncomputable def hR (S0 d : ℕ) (b : IBox) : Fin d → ℝ := fun k => ((b.getD k (0, 0)).2 : ℝ) / S0

/-- `x'` is `x` up to rounding of its entries (numbers of size at most 1, any rounding mode) -/
def Near {d : ℕ} (x' x : Fin d → ℝ) : Prop := ∀ i, |x' i - x i| ≤ 1 / 2 ^ 23

/-- The setup belongs to the network `N`; decided once by the kernel. -/
def SetupOK (P : Setup) (N : List Layer) : Prop :=
  P.Off = off P.X P.H (P.d + 1) ∧ 0 < P.S0 ∧ P.Min + P.r0 < P.H ∧ P.pows = (List.range P.d).map (fun j => P.X ^ (j + 1)) ∧ N ≠ [] ∧
    P.Sout = outScale P.S0 N ∧ P.S0 * 2 ^ 23 + (2 * P.d + 2) * (P.Min * 2 ^ 23 + P.S0) ≤ P.r0 * 2 ^ 46 ∧ NetOK P.H (P.d + 1) P.Off P.Z P.S0 (P.Min + P.r0) P.d N P.layers

/-- the claim holds near `x`: for every input `x'` that is `x` up to rounding and every possible machine evaluation of the network on `x'`.
The claim itself (the program) is read at the same `x'`. -/
def Good (P : Setup) (N : List Layer) (x : Fin P.d → ℝ) : Prop := ∀ x' y, Near x' x → MNet N (List.ofFn x') y → P.claim.holds (List.ofFn x' ++ y)

theorem mkIns_eq (base r : ℕ) (b : IBox) (ps : List ℕ) : mkIns base r b ps = List.zipWith (fun p q => (base + p.1 + p.2 * q, r)) b ps := by
  induction b generalizing ps with
  | nil => simp [mkIns]
  | cons p b ih => cases ps with
    | nil => simp [mkIns]
    | cons q qs => show _ :: mkIns base r b qs = _; rw [ih]; rfl

theorem boxOK_spec {H Min : ℕ} {b : IBox} (h : boxOK H Min b = true) : ∀ p ∈ b, p.1 + p.2 ≤ H + Min ∧ H + p.2 ≤ p.1 + Min ∧ 1 ≤ p.2 := by
  induction b with
  | nil => simp
  | cons p b ih =>
    change bif' (Nat.ble (p.1 + p.2) (H + Min) && (Nat.ble (H + p.2) (p.1 + Min) && Nat.ble 1 p.2)) (boxOK H Min b) false = true at h
    cases hc : (Nat.ble (p.1 + p.2) (H + Min) && (Nat.ble (H + p.2) (p.1 + Min) && Nat.ble 1 p.2)) with
    | false => rw [hc] at h; exact absurd h (by simp)
    | true =>
      rw [hc] at h; simp only [Bool.and_eq_true, Nat.ble_eq] at hc
      intro q hq; rcases List.mem_cons.1 hq with rfl | hq
      · exact hc
      · exact ih h q hq

theorem envOf_ok {X H S : ℕ} {ξ : List ℝ} (hS : 0 < S) {l : List (ℕ × ℕ)} {xs : List ℝ} {A : ℕ} (hA : A < H) (h : List.Forall₂ (EncO X H S ξ A) l xs)
    {tail : List (ℕ × ℕ × ℕ)} {ys : List ℝ} (ht : EnvOK X H ξ tail ys) : EnvOK X H ξ (envOf S l tail) (xs ++ ys) := by
  induction h with
  | nil => exact ht
  | cons hp _ ih => exact List.Forall₂.cons ⟨hS, hp.1, A, hA, hp.2⟩ ih

theorem off_ge {X H : ℕ} (n : ℕ) : H ≤ off X H (n + 1) := by rw [off_succ]; exact Nat.le_add_right _ _

/-- a number with one digit moved by `h` -/
theorem val_unit {X H : ℕ} (hX : X = 2 * H) : ∀ (ξ : List ℝ) (j : ℕ) (hj : j < ξ.length) (h : ℕ), h < H →
    val X H ξ (off X H ξ.length + h * X ^ j) = h * ξ[j] ∧ Small X H h ξ.length (off X H ξ.length + h * X ^ j)
  | [], j, hj, _, _ => by simp at hj
  | t :: ξ, 0, _, h, hh => by
      have X0 : 0 < X := by omega
      have e : off X H (t :: ξ).length + h * X ^ 0 = (H + h) + X * off X H ξ.length := by rw [List.length_cons, off_succ]; ring
      have m : ((H + h) + X * off X H ξ.length) % X = H + h := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
      have d : ((H + h) + X * off X H ξ.length) / X = off X H ξ.length := by rw [Nat.add_mul_div_left _ _ X0, Nat.div_eq_of_lt (by omega), zero_add]
      obtain ⟨v0, s0⟩ := val_off hX (by omega) ξ
      rw [e]; refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [val, m, d, v0]; push_cast; simp
      · show _ % X ≤ _; rw [m]
      · show H ≤ _ % X + _; rw [m]; omega
      · show Small X H h ξ.length (_ / X); rw [d]; exact Small.mono (Nat.zero_le _) s0
  | t :: ξ, j + 1, hj, h, hh => by
      have X0 : 0 < X := by omega
      have e : off X H (t :: ξ).length + h * X ^ (j + 1) = H + X * (off X H ξ.length + h * X ^ j) := by rw [List.length_cons, off_succ]; ring
      have m : (H + X * (off X H ξ.length + h * X ^ j)) % X = H := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
      have d : (H + X * (off X H ξ.length + h * X ^ j)) / X = off X H ξ.length + h * X ^ j := by rw [Nat.add_mul_div_left _ _ X0, Nat.div_eq_of_lt (by omega), zero_add]
      obtain ⟨v0, s0⟩ := val_unit hX ξ j (by simpa using hj) h hh
      rw [e]; refine ⟨?_, ?_, ?_, ?_⟩
      · simp only [val, m, d, v0]; simp
      · show _ % X ≤ _; rw [m]; omega
      · show H ≤ _ % X + _; rw [m]; omega
      · show Small X H h ξ.length (_ / X); rw [d]; exact s0

/-- the box's own coordinates of a point -/
noncomputable def xi (H S0 d : ℕ) (b : IBox) (x : Fin d → ℝ) : Fin d → ℝ := fun k => (x k - cR H S0 d b k) / hR S0 d b k

theorem xi_abs {H S0 d : ℕ} {b : IBox} {x : Fin d → ℝ} (hx : x ∈ cube (cR H S0 d b) (hR S0 d b)) : ∀ t ∈ List.ofFn (xi H S0 d b x), |t| ≤ 1 := by
  intro t ht; obtain ⟨k, rfl⟩ := (List.mem_ofFn' _ _).1 ht
  unfold xi; rw [abs_div]
  exact div_le_one_of_le₀ ((hx k).trans (le_abs_self _)) (abs_nonneg _)

theorem ins_sound {H S0 Min d : ℕ} (hS : 0 < S0) (hMin : Min < H) {b : IBox} (hb : b.length = d) (hbox : boxOK H Min b = true) {x : Fin d → ℝ}
    (hx : x ∈ cube (cR H S0 d b) (hR S0 d b)) {r k : ℕ} (hMr : Min + r < H) {x' : Fin d → ℝ}
    (hn : ∀ i, |(S0 : ℝ) * x i| ≤ Min → |(S0 : ℝ) * x' i - S0 * x i| + k / 2 ^ 23 * |(S0 : ℝ) * x' i| ≤ r) :
    List.Forall₂ (Enc (2 * H) H S0 (1 :: List.ofFn (xi H S0 d b x)) (Min + r) k) (mkIns (off (2 * H) H (d + 1) - H) r b ((List.range d).map fun j => (2 * H) ^ (j + 1))) (List.ofFn x') := by
  rw [mkIns_eq, List.forall₂_iff_get]
  refine ⟨by simp [hb], fun i h1 h2 => ?_⟩
  have hid : i < d := by simpa using h2
  have S0' : (0 : ℝ) < S0 := by exact_mod_cast hS
  have H0 : 0 < H := by omega
  simp only [List.get_eq_getElem, List.getElem_zipWith, List.getElem_map, List.getElem_range, List.getElem_ofFn]
  obtain ⟨b1, b2, b3⟩ := boxOK_spec hbox b[i] (List.getElem_mem _)
  set p := b[i]'(by omega) with hp
  set ξ := List.ofFn (xi H S0 d b x) with hξ
  have lξ : ξ.length = d := by simp [hξ]
  have gd : b.getD i (0, 0) = p := by rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
  obtain ⟨u1, u2⟩ := val_unit (X := 2 * H) (H := H) rfl ξ i (by omega) p.2 (by omega)
  have X0 : 0 < 2 * H := by omega
  have e : off (2 * H) H (d + 1) - H + p.1 + p.2 * (2 * H) ^ (i + 1) = p.1 + (2 * H) * (off (2 * H) H ξ.length + p.2 * (2 * H) ^ i) := by
    rw [lξ, off_succ, Nat.add_sub_cancel_left]; ring
  have m : (p.1 + (2 * H) * (off (2 * H) H ξ.length + p.2 * (2 * H) ^ i)) % (2 * H) = p.1 := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (by omega)]
  have dv : (p.1 + (2 * H) * (off (2 * H) H ξ.length + p.2 * (2 * H) ^ i)) / (2 * H) = off (2 * H) H ξ.length + p.2 * (2 * H) ^ i := by
    rw [Nat.add_mul_div_left _ _ X0, Nat.div_eq_of_lt (by omega), zero_add]
  have xe : (S0 : ℝ) * x ⟨i, hid⟩ = (p.1 - H) + p.2 * ξ[i]'(by omega) := by
    have hxi : ξ[i]'(by omega) = (x ⟨i, hid⟩ - (p.1 - H) / S0) / (p.2 / S0) := by
      simp only [hξ, List.getElem_ofFn, xi, cR, hR, gd]
    have p20 : (p.2 : ℝ) ≠ 0 := by have : 0 < p.2 := b3; positivity
    rw [hxi]; field_simp; ring
  have ab : |ξ[i]'(by omega)| ≤ 1 := xi_abs hx _ (List.getElem_mem _)
  rw [e]
  have hv : val (2 * H) H (1 :: ξ) (p.1 + (2 * H) * (off (2 * H) H ξ.length + p.2 * (2 * H) ^ i)) = S0 * x ⟨i, hid⟩ := by
    simp only [val, m, dv, u1]; rw [xe]; ring
  have sz : |(S0 : ℝ) * x ⟨i, hid⟩| ≤ Min := by
    rw [xe]
    have q1 : (p.1 : ℝ) + p.2 ≤ H + Min := by exact_mod_cast b1
    have q2 : (H : ℝ) + p.2 ≤ p.1 + Min := by exact_mod_cast b2
    have := abs_le.1 ab
    have p2 : (0 : ℝ) ≤ p.2 := by positivity
    rw [abs_le]; constructor <;> nlinarith
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · show |(S0 : ℝ) * x' ⟨i, hid⟩ - val (2 * H) H (1 :: ξ) _| + (k : ℝ) / 2 ^ 23 * |(S0 : ℝ) * x' ⟨i, hid⟩| ≤ (r : ℝ)
    rw [hv]; exact hn _ sz
  · have : (S0 : ℝ) * x' ⟨i, hid⟩ = S0 * x ⟨i, hid⟩ + (S0 * x' ⟨i, hid⟩ - S0 * x ⟨i, hid⟩) := by ring
    have h1 : 0 ≤ (k : ℝ) / 2 ^ 23 * |(S0 : ℝ) * x' ⟨i, hid⟩| := by positivity
    have h2 := hn _ sz
    rw [this]; push_cast; exact (abs_add_le _ _).trans (add_le_add sz (by linarith))
  · show _ % (2 * H) ≤ _; rw [m]; omega
  · show H ≤ _ % (2 * H) + _; rw [m]; omega
  · show Small _ _ _ ξ.length (_ / (2 * H)); rw [dv]; exact Small.mono (by omega) u2

theorem outScale_pos {S : ℕ} (hS : 0 < S) (N : List Layer) : 0 < outScale S N := by
  unfold outScale; induction N generalizing S with
  | nil => simpa using hS
  | cons L N ih => simp only [List.foldl_cons]; exact ih (by positivity)

/-- one box: network and environment -/
theorem leafK_sound {P : Setup} {N : List Layer} (ok : SetupOK P N) {b : IBox} (hb : b.length = P.d) {x x' : Fin P.d → ℝ} (hx : x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b))
    (hn : Near x' x) {y : List ℝ} (hy : MNet N (List.ofFn x') y) {α : Type} {bot v : α} {k : List (ℕ × ℕ × ℕ) → α} (hk : leafK bot P b k = v) :
    v = bot ∨ ∃ env, k env = v ∧ EnvOK P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x)) env (List.ofFn x' ++ y) := by
  obtain ⟨o1, o2, o3, o4, o5, o6, o8, o7⟩ := ok
  unfold leafK at hk
  cases hc : boxOK P.H P.Min b with
  | false => rw [hc] at hk; exact Or.inl hk.symm
  | true =>
    rw [hc] at hk
    have hr : ∀ i, |(P.S0 : ℝ) * x i| ≤ P.Min → |(P.S0 : ℝ) * x' i - P.S0 * x i| + ((2 * P.d + 2 : ℕ) : ℝ) / 2 ^ 23 * |(P.S0 : ℝ) * x' i| ≤ P.r0 := by
      intro i hi
      have h1 : (P.S0 : ℝ) * 2 ^ 23 + (2 * P.d + 2) * (P.Min * 2 ^ 23 + P.S0) ≤ P.r0 * 2 ^ 46 := by exact_mod_cast o8
      have h2 : |(P.S0 : ℝ) * x' i - P.S0 * x i| ≤ P.S0 / 2 ^ 23 := by
        rw [← mul_sub, abs_mul, abs_of_nonneg (by positivity)]
        calc (P.S0 : ℝ) * |x' i - x i| ≤ P.S0 * (1 / 2 ^ 23) := mul_le_mul_of_nonneg_left (hn i) (by positivity)
          _ = _ := by ring
      have h3 : |(P.S0 : ℝ) * x' i| ≤ P.Min + P.S0 / 2 ^ 23 := by
        have : (P.S0 : ℝ) * x' i = P.S0 * x i + (P.S0 * x' i - P.S0 * x i) := by ring
        rw [this]; exact (abs_add_le _ _).trans (add_le_add hi h2)
      have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : (0 : ℝ) ≤ ((2 * P.d + 2 : ℕ) : ℝ) / 2 ^ 23)
      refine (add_le_add h2 h4).trans ?_
      have : (P.S0 : ℝ) / 2 ^ 23 + ((2 * P.d + 2 : ℕ) : ℝ) / 2 ^ 23 * (P.Min + P.S0 / 2 ^ 23) = ((P.S0 : ℝ) * 2 ^ 23 + (2 * P.d + 2) * (P.Min * 2 ^ 23 + P.S0)) / 2 ^ 46 := by
        push_cast; field_simp
      rw [this, div_le_iff₀ (by positivity)]; exact h1
    have hins := ins_sound o2 (by omega) hb hc hx o3 hr
    have lξ : (List.ofFn (xi P.H P.S0 P.d b x)).length = P.d := by simp
    have hξ := xi_abs hx
    have e1 : ∀ r, mkIns (Nat.sub P.Off P.H) r b P.pows = mkIns (off (2 * P.H) P.H (P.d + 1) - P.H) r b ((List.range P.d).map fun j => (2 * P.H) ^ (j + 1)) := by intro r; rw [o1, o4]; rfl
    change netK bot P.X P.H (P.d + 1) P.Off P.Z P.layers (mkIns (Nat.sub P.Off P.H) P.r0 b P.pows) (fun o => k (envOf P.S0 (mkIns (Nat.sub P.Off P.H) P.r0 b P.pows) (envOf P.Sout o []))) = v at hk
    rw [e1] at hk
    set ins := mkIns (off (2 * P.H) P.H (P.d + 1) - P.H) P.r0 b ((List.range P.d).map fun j => (2 * P.H) ^ (j + 1)) with hinsdef
    have lin : ins.length = P.d := by rw [hins.length_eq]; simp
    have := netK_sound (X := P.X) (H := P.H) rfl (bot := bot) (v := v) (Z := P.Z) hξ N P.layers P.S0 (P.Min + P.r0) P.d ins (List.ofFn x') y
      (fun o => k (envOf P.S0 ins (envOf P.Sout o []))) o5 o2 (by rw [lξ, ← o1]; exact o7) hins lin hy (by rw [lξ, ← o1]; exact hk)
    rcases this with h0 | ⟨o, A, hA, h1, h2⟩
    · exact Or.inl h0
    · refine Or.inr ⟨_, h1, ?_⟩
      have hout : EnvOK P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x)) (envOf P.Sout o []) (y ++ []) := by
        rw [o6]; exact envOf_ok (outScale_pos o2 N) hA h2 List.Forall₂.nil
      rw [List.append_nil] at hout
      exact envOf_ok o2 o3 (hins.imp fun _ _ h => ⟨(le_add_of_nonneg_right (by positivity)).trans h.1, h.2.2⟩) hout

theorem leafB_sound {P : Setup} {N : List Layer} (ok : SetupOK P N) {b : IBox} (hb : b.length = P.d) (h : leafB P b = true)
    {x : Fin P.d → ℝ} (hx : x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b)) : Good P N x := by
  intro x' y hn hy
  rcases leafK_sound ok hb hx hn hy h with h0 | ⟨env, h1, h2⟩
  · exact absurd h0 (by simp)
  · have lξ : (List.ofFn (xi P.H P.S0 P.d b x)).length = P.d := by simp
    have o3 := ok.2.2.1
    refine clB_sound (X := P.X) rfl (by omega) (xi_abs hx) h2 P.claim ?_
    rw [lξ, ← ok.1]; exact h1

theorem leafR_sound {P : Setup} {N : List Layer} (ok : SetupOK P N) {b : IBox} (hb : b.length = P.d) (i : ℕ)
    {x x' : Fin P.d → ℝ} (hx : x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b)) (hn : Near x' x) {y : List ℝ} (hy : MNet N (List.ofFn x') y) :
    (leafR P i b).means P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x)) (P.claim.holds (List.ofFn x' ++ y)) := by
  obtain ⟨v, hv⟩ : ∃ v, leafR P i b = v := ⟨_, rfl⟩
  rw [hv]
  rcases leafK_sound ok hb hx hn hy hv with h0 | ⟨env, h1, h2⟩
  · rw [h0]; trivial
  · have lξ : (List.ofFn (xi P.H P.S0 P.d b x)).length = P.d := by simp
    have o3 := ok.2.2.1
    have := clR_sound (X := P.X) rfl (by omega) (xi_abs hx) h2 (Nat.succ i) P.claim
    rw [lξ, ← ok.1] at this
    rw [← h1]; exact this

/-- a packed number as an affine function of the box coordinates -/
theorem val_ofFn (X H : ℕ) : ∀ {d : ℕ} (ξ : Fin d → ℝ) (a : ℕ), val X H (List.ofFn ξ) a = ∑ k : Fin d, (((a / X ^ (k : ℕ) % X : ℕ) : ℝ) - H) * ξ k
  | 0, ξ, a => by simp [val]
  | d + 1, ξ, a => by
      rw [List.ofFn_succ, Fin.sum_univ_succ]; simp only [val]
      rw [val_ofFn X H (fun k => ξ k.succ) (a / X)]
      congr 1
      · simp
      · apply Finset.sum_congr rfl; intro k _
        rw [Fin.val_succ, pow_succ', Nat.div_div_eq_div_mul]

theorem radD_eq_sum (X H : ℕ) : ∀ (d a : ℕ), ((radD X H d a : ℕ) : ℝ) = ∑ k : Fin d, |((a / X ^ (k : ℕ) % X : ℕ) : ℝ) - H|
  | 0, a => by simp [radD_zero]
  | d + 1, a => by
      rw [radD_succ, Fin.sum_univ_succ]; push_cast
      rw [radD_eq_sum X H d (a / X)]
      congr 1
      · simp only [Fin.val_zero, pow_zero, Nat.div_one]
        rcases le_total H (a % X) with h | h
        · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h, abs_of_nonneg (sub_nonneg.2 (by exact_mod_cast h))]; simp
        · rw [Nat.sub_eq_zero_of_le h, Nat.cast_sub h, abs_of_nonpos (sub_nonpos.2 (by exact_mod_cast h))]; simp
      · apply Finset.sum_congr rfl; intro k _
        rw [Fin.val_succ, pow_succ', Nat.div_div_eq_div_mul]

theorem dist0_eq (H p : ℕ) : ((dist0 H p : ℕ) : ℝ) = |(p : ℝ) - H| := by
  show (((p - H) + (H - p) : ℕ) : ℝ) = _
  rcases le_total H p with h | h
  · rw [Nat.sub_eq_zero_of_le h, Nat.add_zero, Nat.cast_sub h, abs_of_nonneg (sub_nonneg.2 (by exact_mod_cast h))]
  · rw [Nat.sub_eq_zero_of_le h, Nat.zero_add, Nat.cast_sub h, abs_of_nonpos (sub_nonpos.2 (by exact_mod_cast h))]; ring

/-- the volume of one strip -/
theorem strip_volume {H S0 d : ℕ} (b : IBox) (hpos : ∀ k, 0 < hR S0 d b k) (s : Strip) :
    volume {x | x ∈ cube (cR H S0 d b) (hR S0 d b) ∧ s.hit (2 * H) H (1 :: List.ofFn (xi H S0 d b x))} ≤
      ENNReal.ofReal ((stripShare (2 * H) H d s : ℝ) / 2 ^ 20) * volume (cube (cR H S0 d b) (hR S0 d b)) := by
  set C := cube (cR H S0 d b) (hR S0 d b) with hC
  set X := 2 * H with hX
  have full : ∀ P : (Fin d → ℝ) → Prop, volume {x | x ∈ C ∧ P x} ≤ ENNReal.ofReal ((1048576 : ℕ) / 2 ^ 20 : ℝ) * volume C := by
    intro P
    have : ((1048576 : ℕ) / 2 ^ 20 : ℝ) = 1 := by norm_num
    rw [this, ENNReal.ofReal_one, one_mul]; exact measure_mono fun x hx => hx.1
  unfold stripShare
  cases c1 : (Nat.ble 1 s.i && Nat.ble s.i d) with
  | false => exact full _
  | true =>
    simp only [Bool.and_eq_true, Nat.ble_eq] at c1
    set g := dist0 H (digit X s.i s.a) with hg
    set li := dist0 H (digit X s.i s.l) with hli
    cases c2 : Nat.beq (Nat.mul s.κ g) 0 with
    | true => simp only [c2]; exact full _
    | false =>
      simp only [c2]
      have κg : 0 < s.κ * g := by
        rcases Nat.eq_zero_or_pos (s.κ * g) with h | h
        · have h : Nat.mul s.κ g = 0 := h
          rw [h] at c2; exact absurd c2 (by decide)
        · exact h
      have κ0 : (0 : ℝ) < s.κ := by exact_mod_cast Nat.pos_of_mul_pos_right κg
      have g0 : (0 : ℝ) < g := by exact_mod_cast Nat.pos_of_mul_pos_left κg
      let kk : Fin d := ⟨s.i - 1, by omega⟩
      have hkk : (kk : ℕ) + 1 = s.i := by show s.i - 1 + 1 = s.i; omega
      set G : Fin d → ℝ := fun k => ((s.a / X / X ^ (k : ℕ) % X : ℕ) : ℝ) - H with hG
      set E : Fin d → ℝ := fun k => ((s.l / X / X ^ (k : ℕ) % X : ℕ) : ℝ) - H with hE
      have dig : ∀ a : ℕ, a / X / X ^ (kk : ℕ) % X = digit X s.i a := by
        intro a; unfold digit; rw [Nat.div_div_eq_div_mul, ← pow_succ', hkk]; rfl
      have hGg : |G kk| = g := by rw [hG]; simp only; rw [dig, hg, dist0_eq]
      have hEl : |E kk| = li := by rw [hE]; simp only; rw [dig, hli, dist0_eq]
      set u₀ : ℝ := ((s.ρ : ℝ) - (((s.l % X : ℕ) : ℝ) - H) + li) / s.κ with hu₀
      set u : Fin d → ℝ := fun k => if k = kk then 0 else -(E k) / s.κ with hu
      have st := volume_strip_le (cR H S0 d b) (hR S0 d b) hpos (((s.a % X : ℕ) : ℝ) - H) s.r u₀ G u kk
        (by intro h; rw [h, abs_zero] at hGg; exact g0.ne hGg) (by positivity) (by simp [hu])
      refine (measure_mono ?_).trans (st.trans (mul_le_mul' (ENNReal.ofReal_le_ofReal ?_) le_rfl))
      · rintro x ⟨hx, h1, h2⟩
        have xk : |xi H S0 d b x kk| ≤ 1 := xi_abs hx _ ((List.mem_ofFn' _ _).2 ⟨kk, rfl⟩)
        simp only [val, mul_one] at h1 h2; rw [val_ofFn] at h1 h2; rw [val_ofFn] at h2
        refine ⟨hx, h1, ?_⟩
        change (((s.a % X : ℕ) : ℝ) - H) + ∑ k, G k * xi H S0 d b x k ≤ u₀ + ∑ k, u k * xi H S0 d b x k
        have sp : ∑ k, u k * xi H S0 d b x k = (E kk * xi H S0 d b x kk - ∑ k, E k * xi H S0 d b x k) / s.κ := by
          rw [← Finset.sum_erase_add _ _ (Finset.mem_univ kk), ← Finset.sum_erase_add _ (fun k => E k * xi H S0 d b x k) (Finset.mem_univ kk)]
          have : ∑ k ∈ Finset.univ.erase kk, u k * xi H S0 d b x k = -(∑ k ∈ Finset.univ.erase kk, E k * xi H S0 d b x k) / s.κ := by
            rw [neg_div, Finset.sum_div, ← Finset.sum_neg_distrib]; apply Finset.sum_congr rfl; intro k hk
            simp only [hu, ite_eq_right (Finset.ne_of_mem_erase hk)]; ring
          rw [this]; simp only [hu, ite_true]; ring
        have low : -(li : ℝ) ≤ E kk * xi H S0 d b x kk := by
          have := neg_abs_le (E kk * xi H S0 d b x kk)
          rw [abs_mul, hEl] at this
          have h3 : (li : ℝ) * |xi H S0 d b x kk| ≤ li := mul_le_of_le_one_right (by positivity) xk
          linarith
        rw [sp, hu₀, ← add_div, le_div_iff₀ κ0]
        change (s.κ : ℝ) * ((((s.a % X : ℕ) : ℝ) - H) + ∑ k, G k * xi H S0 d b x k) ≤ s.ρ - ((((s.l % X : ℕ) : ℝ) - H) + ∑ k, E k * xi H S0 d b x k) at h2
        nlinarith [h2, low]
      · -- the numbers
        have su : ∑ k, |u k| = ((radD X H d (s.l / X) : ℕ) - li) / s.κ := by
          rw [radD_eq_sum, ← Finset.sum_erase_add _ _ (Finset.mem_univ kk), ← Finset.sum_erase_add _ (fun k : Fin d => |((s.l / X / X ^ (k : ℕ) % X : ℕ) : ℝ) - H|) (Finset.mem_univ kk)]
          have e1 : |((s.l / X / X ^ (kk : ℕ) % X : ℕ) : ℝ) - H| = li := hEl
          rw [e1, add_sub_cancel_right, Finset.sum_div]
          simp only [hu, ite_true, abs_zero, add_zero]
          apply Finset.sum_congr rfl; intro k hk
          rw [ite_eq_right (Finset.ne_of_mem_erase hk), abs_div, abs_neg, abs_of_pos κ0]
        have mu : max u₀ 0 ≤ (((s.ρ + H - s.l % X : ℕ) : ℝ) + li) / s.κ := by
          have : (s.ρ : ℝ) + H - ((s.l % X : ℕ) : ℝ) ≤ ((s.ρ + H - s.l % X : ℕ) : ℝ) := by
            rcases le_total (s.l % X) (s.ρ + H) with h | h
            · rw [Nat.cast_sub h]; push_cast; exact le_rfl
            · rw [Nat.sub_eq_zero_of_le h]; push_cast; have : ((s.l % X : ℕ) : ℝ) ≥ s.ρ + H := by exact_mod_cast h
              linarith
          refine max_le ?_ (by positivity)
          rw [hu₀]; exact div_le_div_of_nonneg_right (by linarith) κ0.le
        set A : ℕ := 4 * (s.ρ + H - s.l % X) + 4 * (s.κ * s.r) + (3 * li + radD X H d (s.l / X)) with hA
        have key : (max u₀ 0 + s.r + (∑ k, |u k|) / 4) / (2 * |G kk|) ≤ (A : ℝ) / (8 * (s.κ * g)) := by
          rw [hGg, su, div_le_div_iff₀ (by positivity) (by positivity)]
          have : max u₀ 0 + s.r + ((radD X H d (s.l / X) : ℕ) - li) / s.κ / 4 ≤ (A : ℝ) / (4 * s.κ) := by
            have e : (A : ℝ) / (4 * s.κ) = (((s.ρ + H - s.l % X : ℕ) : ℝ) + li) / s.κ + s.r + ((radD X H d (s.l / X) : ℕ) - li) / s.κ / 4 := by
              rw [hA]; push_cast; field_simp; ring
            rw [e]; linarith
          calc (max u₀ 0 + s.r + ((radD X H d (s.l / X) : ℕ) - li) / s.κ / 4) * (8 * (s.κ * g)) ≤ (A : ℝ) / (4 * s.κ) * (8 * (s.κ * g)) := mul_le_mul_of_nonneg_right this (by positivity)
            _ = (A : ℝ) * (2 * g) := by field_simp; ring
        refine key.trans ?_
        have B0 : 0 < 8 * (s.κ * g) := by positivity
        have := Nat.lt_div_mul_add (a := 1048576 * A) (b := 8 * (s.κ * g)) B0
        have h' : 1048576 * A ≤ (1048576 * A / (8 * (s.κ * g)) + 1) * (8 * (s.κ * g)) := by rw [add_mul, one_mul]; omega
        have h' : ((1048576 * A : ℕ) : ℝ) ≤ (((1048576 * A / (8 * (s.κ * g)) + 1) * (8 * (s.κ * g)) : ℕ) : ℝ) := by exact_mod_cast h'
        change (A : ℝ) / (8 * (s.κ * g)) ≤ ((1048576 * A / (8 * (s.κ * g)) + 1 : ℕ) : ℝ) / 2 ^ 20
        rw [div_le_div_iff₀ (by exact_mod_cast B0) (by positivity)]
        push_cast at h' ⊢; linarith

theorem leaf_volume {P : Setup} {N : List Layer} (ok : SetupOK P N) {b : IBox} (hb : b.length = P.d) (i : ℕ) :
    volume {x | x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b) ∧ ¬ Good P N x} ≤
      ENNReal.ofReal ((frac P.X P.H P.d (leafR P i b) : ℝ) / 2 ^ 20) * volume (cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b)) := by
  set C := cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b) with hC
  have full : volume {x | x ∈ C ∧ ¬ Good P N x} ≤ ENNReal.ofReal ((1048576 : ℕ) / 2 ^ 20 : ℝ) * volume C := by
    have : ((1048576 : ℕ) / 2 ^ 20 : ℝ) = 1 := by norm_num
    rw [this, ENNReal.ofReal_one, one_mul]; exact measure_mono fun x hx => hx.1
  have hs := fun x (hx : x ∈ C) (x' : Fin P.d → ℝ) (y : List ℝ) (hn : Near x' x) (hy : MNet N (List.ofFn x') y) => leafR_sound ok hb i hx hn hy
  cases hr : leafR P i b with
  | bad => exact full
  | ok =>
    have : {x | x ∈ C ∧ ¬ Good P N x} = ∅ := by
      ext x; simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_and, not_not]
      intro hx x' y hn hy; have := hs x hx x' y hn hy; rw [hr] at this; exact this
    rw [this, measure_empty]; exact zero_le
  | strips S =>
    change volume _ ≤ ENNReal.ofReal (((bif' (Nat.ble 1048576 (sharesOf P.X P.H P.d S)) 1048576 (sharesOf P.X P.H P.d S) : ℕ) : ℝ) / 2 ^ 20) * _
    cases c1 : Nat.ble 1048576 (sharesOf P.X P.H P.d S) with
    | true => exact full
    | false =>
      rw [bif'_false]
      have hpos : ∀ k, 0 < hR P.S0 P.d b k := by
        have : boxOK P.H P.Min b = true := by
          by_contra h; have h := Bool.eq_false_iff.2 h
          have : leafR P i b = Res.bad := by unfold leafR leafK; rw [h]
          rw [this] at hr; exact absurd hr (by simp)
        intro k
        have hk : (k : ℕ) < b.length := by rw [hb]; exact k.2
        have := (boxOK_spec this b[(k : ℕ)] (List.getElem_mem _)).2.2
        unfold hR; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]
        exact div_pos (by exact_mod_cast this) (by exact_mod_cast ok.2.1)
      -- every bad point lies in one of the strips
      have cover : volume {x | x ∈ C ∧ ¬ Good P N x} ≤ volume {x | x ∈ C ∧ ∃ σ ∈ S, σ.hit P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x))} := by
        refine measure_mono ?_
        rintro x ⟨hx, hbad⟩
        unfold Good at hbad; push Not at hbad
        obtain ⟨x', y, hn, hy, hno⟩ := hbad
        have := hs x hx x' y hn hy; rw [hr] at this
        exact ⟨hx, this.resolve_left hno⟩
      refine cover.trans ?_
      clear cover hr c1
      induction S with
      | nil => simp
      | cons σ S ih =>
        have e : ((sharesOf P.X P.H P.d (σ :: S) : ℕ) : ℝ) / 2 ^ 20 = (stripShare P.X P.H P.d σ : ℝ) / 2 ^ 20 + (sharesOf P.X P.H P.d S : ℝ) / 2 ^ 20 := by
          show ((stripShare P.X P.H P.d σ + sharesOf P.X P.H P.d S : ℕ) : ℝ) / _ = _; push_cast; ring
        rw [e, ENNReal.ofReal_add (by positivity) (by positivity), add_mul]
        refine (measure_mono (t := {x | x ∈ C ∧ σ.hit P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x))} ∪ {x | x ∈ C ∧ ∃ τ ∈ S, τ.hit P.X P.H (1 :: List.ofFn (xi P.H P.S0 P.d b x))}) ?_).trans
          ((measure_union_le _ _).trans (add_le_add (strip_volume b hpos σ) ih))
        rintro x ⟨hx, τ, hτ, h⟩
        rcases List.mem_cons.1 hτ with rfl | hτ
        · exact Or.inl ⟨hx, h⟩
        · exact Or.inr ⟨hx, τ, hτ, h⟩

/-- what a cut does to centre and half-widths -/
theorem split_sound {H S0 d i : ℕ} {b : IBox} (hb : b.length = d) (hi : i < d) {p : ℕ × ℕ} (hp : b.getD i (0, 0) = p) (h2 : 2 * (p.2 / 2) = p.2) (hle : p.2 / 2 ≤ p.1) :
    cR H S0 d (b.set i (p.1 - p.2 / 2, p.2 / 2)) = Function.update (cR H S0 d b) ⟨i, hi⟩ (cR H S0 d b ⟨i, hi⟩ - hR S0 d b ⟨i, hi⟩ / 2) ∧
    cR H S0 d (b.set i (p.1 + p.2 / 2, p.2 / 2)) = Function.update (cR H S0 d b) ⟨i, hi⟩ (cR H S0 d b ⟨i, hi⟩ + hR S0 d b ⟨i, hi⟩ / 2) ∧
    (∀ c, hR S0 d (b.set i (c, p.2 / 2)) = Function.update (hR S0 d b) ⟨i, hi⟩ (hR S0 d b ⟨i, hi⟩ / 2)) := by
  have gs : ∀ (q : ℕ × ℕ) (k : ℕ), (b.set i q).getD k (0, 0) = if k = i then q else b.getD k (0, 0) := by
    intro q k; simp only [List.getD_eq_getElem?_getD, List.getElem?_set]
    by_cases h : i = k
    · subst h; simp [hb, hi]
    · simp [h, Ne.symm h]
  have h2' : ((p.2 / 2 : ℕ) : ℝ) = (p.2 : ℝ) / 2 := by have : ((2 * (p.2 / 2) : ℕ) : ℝ) = p.2 := by rw [h2]
                                                       push_cast at this; linarith
  refine ⟨?_, ?_, fun c => ?_⟩ <;> ext k <;> by_cases h : k = ⟨i, hi⟩
  · subst h; simp only [cR, hR, gs, Function.update_self, ite_true, hp]; rw [Nat.cast_sub hle, h2']; ring
  · rw [Function.update_of_ne h]; simp only [cR, gs]; rw [ite_eq_right (fun h' => h (Fin.ext h'))]
  · subst h; simp only [cR, hR, gs, Function.update_self, ite_true, hp]; push_cast; rw [h2']; ring
  · rw [Function.update_of_ne h]; simp only [cR, gs]; rw [ite_eq_right (fun h' => h (Fin.ext h'))]
  · subst h; simp only [hR, gs, Function.update_self, ite_true, hp]; rw [h2']; ring
  · rw [Function.update_of_ne h]; simp only [hR, gs]; rw [ite_eq_right (fun h' => h (Fin.ext h'))]

theorem splitK_sound {α : Type} {bot v : α} {i : ℕ} {b : IBox} {k : IBox → IBox → α} (h : splitK bot i b k = v) :
    v = bot ∨ (i < b.length ∧ ∃ p, b.getD i (0, 0) = p ∧ 2 * (p.2 / 2) = p.2 ∧ p.2 / 2 ≤ p.1 ∧ k (b.set i (p.1 - p.2 / 2, p.2 / 2)) (b.set i (p.1 + p.2 / 2, p.2 / 2)) = v) := by
  unfold splitK at h
  obtain ⟨p, hp⟩ : ∃ p, b.getD i (0, 0) = p := ⟨_, rfl⟩
  rw [hp] at h
  cases hc : (Nat.beq (Nat.mul 2 (Nat.div p.2 2)) p.2 && (Nat.ble (Nat.div p.2 2) p.1 && Nat.ble (Nat.succ i) b.length)) with
  | false => simp only [hc] at h; exact Or.inl h.symm
  | true =>
    simp only [hc] at h; simp only [Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at hc
    exact Or.inr ⟨hc.2.2, p, hp, hc.1, hc.2.1, h⟩

/-- **The claim holds everywhere in the box.** -/
theorem tree_all {P : Setup} {N : List Layer} (ok : SetupOK P N) (t : Tr) : ∀ {b : IBox}, b.length = P.d → treeB P t b = true →
    ∀ x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b), Good P N x := by
  induction t with
  | leaf i => intro b hb h x hx; exact leafB_sound ok hb h hx
  | node i l r il ir =>
    intro b hb h x hx
    rcases splitK_sound (bot := false) (v := true) (k := fun bl br => bif' (treeB P l bl) (treeB P r br) false) h with h0 | ⟨hi, p, hp, h2, hle, h3⟩
    · exact absurd h0 (by simp)
    obtain ⟨s1, s2, s3⟩ := split_sound (H := P.H) (S0 := P.S0) hb (hb ▸ hi) hp h2 hle
    cases c1 : treeB P l (b.set i (p.1 - p.2 / 2, p.2 / 2)) with
    | false => simp only [c1] at h3; exact absurd h3 (by simp)
    | true =>
      simp only [c1] at h3
      have hL := il (b := b.set i (p.1 - p.2 / 2, p.2 / 2)) (by simpa using hb) c1
      have hRr := ir (b := b.set i (p.1 + p.2 / 2, p.2 / 2)) (by simpa using hb) h3
      rw [s1, s3] at hL; rw [s2, s3] at hRr
      set j : Fin P.d := ⟨i, hb ▸ hi⟩
      rcases le_total (x j) (cR P.H P.S0 P.d b j) with hle' | hle'
      · refine hL x fun k => ?_
        by_cases hk : k = j
        · subst hk; rw [Function.update_self, Function.update_self]
          have := abs_le.1 (hx j); rw [abs_le]; constructor <;> linarith
        · rw [Function.update_of_ne hk, Function.update_of_ne hk]; exact hx k
      · refine hRr x fun k => ?_
        by_cases hk : k = j
        · subst hk; rw [Function.update_self, Function.update_self]
          have := abs_le.1 (hx j); rw [abs_le]; constructor <;> linarith
        · rw [Function.update_of_ne hk, Function.update_of_ne hk]; exact hx k

/-- **The claim fails on at most the counted share of the volume.** -/
theorem tree_volume {P : Setup} {N : List Layer} (ok : SetupOK P N) (t : Tr) : ∀ (T : ℕ) {b : IBox}, b.length = P.d →
    volume {x | x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b) ∧ ¬ Good P N x} ≤
      ENNReal.ofReal ((treeN P t T b : ℝ) / 2 ^ (20 + T)) * volume (cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b)) := by
  have full : ∀ (T : ℕ) (b : IBox), volume {x | x ∈ cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b) ∧ ¬ Good P N x} ≤
      ENNReal.ofReal (((1048576 * 2 ^ T : ℕ) : ℝ) / 2 ^ (20 + T)) * volume (cube (cR P.H P.S0 P.d b) (hR P.S0 P.d b)) := by
    intro T b
    have : (((1048576 * 2 ^ T : ℕ) : ℝ) / 2 ^ (20 + T)) = 1 := by push_cast; rw [pow_add]; field_simp; norm_num
    rw [this, ENNReal.ofReal_one, one_mul]; exact measure_mono fun x hx => hx.1
  induction t with
  | leaf i =>
    intro T b hb
    have := leaf_volume ok hb i
    have e : ((treeN P (Tr.leaf i) T b : ℕ) : ℝ) / 2 ^ (20 + T) = (frac P.X P.H P.d (leafR P i b) : ℝ) / 2 ^ 20 := by
      show ((frac P.X P.H P.d (leafR P i b) * 2 ^ T : ℕ) : ℝ) / _ = _; push_cast; rw [pow_add]; field_simp
    rw [e]; exact this
  | node i l r il ir =>
    intro T b hb
    cases T with
    | zero =>
      have e : treeN P (Tr.node i l r) 0 b = 1048576 * 2 ^ 0 := rfl
      rw [e]; exact full 0 b
    | succ T =>
      obtain ⟨v, hv⟩ : ∃ v, treeN P (Tr.node i l r) (T + 1) b = v := ⟨_, rfl⟩
      rw [hv]
      rcases splitK_sound (k := fun bl br => treeN P l T bl + treeN P r T br) hv with h0 | ⟨hi, p, hp, h2, hle, h3⟩
      · rw [h0]; exact full (T + 1) b
      obtain ⟨s1, s2, s3⟩ := split_sound (H := P.H) (S0 := P.S0) hb (hb ▸ hi) hp h2 hle
      set j : Fin P.d := ⟨i, hb ▸ hi⟩
      set c := cR P.H P.S0 P.d b with hc
      set h := hR P.S0 P.d b with hh
      have hj : 0 ≤ h j := by rw [hh]; unfold hR; positivity
      have L := il T (b := b.set i (p.1 - p.2 / 2, p.2 / 2)) (by simpa using hb)
      have R := ir T (b := b.set i (p.1 + p.2 / 2, p.2 / 2)) (by simpa using hb)
      rw [s1, s3] at L; rw [s2, s3] at R
      rw [volume_half c _ h j hj] at L R
      have sp := volume_split_le {x | ¬ Good P N x} c h j
      have e0 : ∀ C : Set (Fin P.d → ℝ), {x | ¬ Good P N x} ∩ C = {x | x ∈ C ∧ ¬ Good P N x} := by intro C; ext x; exact and_comm
      rw [e0, e0, e0] at sp
      refine sp.trans ((add_le_add L R).trans ?_)
      rw [← add_mul, ← ENNReal.ofReal_add (by positivity) (by positivity), ← h3]
      have half : ∀ q : ℝ, 0 ≤ q → ENNReal.ofReal q * (volume (cube c h) / 2) = ENNReal.ofReal (q / 2) * volume (cube c h) := by
        intro q hq; rw [ENNReal.ofReal_div_of_pos (by norm_num), ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul, ENNReal.ofReal_ofNat]; ring
      rw [half _ (by positivity)]
      refine mul_le_mul' (ENNReal.ofReal_le_ofReal (le_of_eq ?_)) le_rfl
      push_cast; rw [← add_assoc, pow_succ]; field_simp

end PR
