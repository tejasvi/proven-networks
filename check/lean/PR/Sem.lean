import Mathlib

/-! # What a network computes: exactly, and by machine

Weights are integers over a power of two, so every float32 weight is represented exactly. `MNet net x y` says that `y` is
a possible result of running the network on `x` by float32 arithmetic: every product and every addition may be off by a
relative error of `2^-23` plus `2^-100` (enough for every IEEE rounding mode and for hardware that treats very small numbers
as zero, as long as no weight exceeds `2^26`), products may also be exact (fused multiply-add), and the terms of a sum may be
added in any order and with any bracketing. Overflow is not modelled. Exact evaluation is one of the possible results. -/

namespace PR

/-- One fully connected layer: weight `W[i][j] / 2^s`, bias `b[i] / 2^s`. -/
structure Layer where
  s : ℕ
  W : List (List ℤ)
  b : List ℤ

/-- `v` is a possible machine value of the real number `r`. -/
def Rnd (r v : ℝ) : Prop := |v - r| ≤ |r| / 2 ^ 23 + 1 / 2 ^ 100

/-- `v` is a possible machine sum of the numbers in the list, in any order and with any bracketing. -/
inductive MSum : List ℝ → ℝ → Prop
  | one (a : ℝ) : MSum [a] a
  | add {l₁ l₂ l : List ℝ} {a b v : ℝ} : MSum l₁ a → MSum l₂ b → l.Perm (l₁ ++ l₂) → Rnd (a + b) v → MSum l v

/-- the exact products of one unit -/
noncomputable def prods (s : ℕ) (row : List ℤ) (x : List ℝ) : List ℝ :=
  List.zipWith (fun (w : ℤ) (t : ℝ) => (w : ℝ) / 2 ^ s * t) row x

/-- `y` is a possible machine value of one unit (before the activation). -/
def MUnit (s : ℕ) (row : List ℤ) (b : ℤ) (x : List ℝ) (y : ℝ) : Prop :=
  ∃ p : List ℝ, List.Forall₂ Rnd (prods s row x) p ∧ MSum ((b : ℝ) / 2 ^ s :: p) y

/-- possible machine values of a layer, unit by unit -/
def MRows (s : ℕ) (x : List ℝ) : List (List ℤ) → List ℤ → List ℝ → Prop
  | row :: W, b :: bs, y :: ys => MUnit s row b x y ∧ MRows s x W bs ys
  | [], [], [] => True
  | _, _, _ => False

/-- possible machine values of the network's outputs; ReLU follows every layer but the last -/
def MNet : List Layer → List ℝ → List ℝ → Prop
  | [], x, y => y = x
  | [L], x, y => MRows L.s x L.W L.b y
  | L :: L' :: Ls, x, y => ∃ z, MRows L.s x L.W L.b z ∧ MNet (L' :: Ls) (z.map fun t => max t 0) y

/-- exact value of one unit -/
noncomputable def unitR (s : ℕ) (row : List ℤ) (b : ℤ) (x : List ℝ) : ℝ := (b : ℝ) / 2 ^ s + (prods s row x).sum

/-- exact values of a layer -/
noncomputable def rowsR (s : ℕ) (x : List ℝ) (W : List (List ℤ)) (b : List ℤ) : List ℝ :=
  List.zipWith (fun row c => unitR s row c x) W b

/-- the network as a function on real numbers -/
noncomputable def netR : List Layer → List ℝ → List ℝ
  | [], x => x
  | [L], x => rowsR L.s x L.W L.b
  | L :: L' :: Ls, x => netR (L' :: Ls) ((rowsR L.s x L.W L.b).map fun t => max t 0)

theorem Rnd.refl (r : ℝ) : Rnd r r := by
  unfold Rnd; simp only [sub_self, abs_zero]; positivity

theorem MSum.exact : ∀ (l : List ℝ), l ≠ [] → MSum l l.sum
  | [], h => absurd rfl h
  | [a], _ => by simpa using MSum.one a
  | a :: b :: l, _ => by
      have h := MSum.add (MSum.one a) (MSum.exact (b :: l) (by simp)) (List.Perm.refl _) (Rnd.refl _)
      simpa using h

theorem MRows.exact (s : ℕ) (x : List ℝ) : ∀ (W : List (List ℤ)) (b : List ℤ), W.length = b.length → MRows s x W b (rowsR s x W b)
  | [], [], _ => trivial
  | row :: W, c :: bs, h => ⟨⟨_, List.forall₂_same.2 fun _ _ => Rnd.refl _, by
      have := MSum.exact ((c : ℝ) / 2 ^ s :: prods s row x) (by simp); simpa [unitR] using this⟩,
      MRows.exact s x W bs (by simpa using h)⟩
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-- Exact evaluation is one of the possible machine evaluations, so every theorem about `MNet` also holds for `netR`. -/
theorem MNet.exact : ∀ (N : List Layer) (x : List ℝ), (∀ L ∈ N, L.W.length = L.b.length) → MNet N x (netR N x)
  | [], _, _ => rfl
  | [L], x, h => MRows.exact _ _ _ _ (h L (by simp))
  | L :: L' :: Ls, x, h => ⟨_, MRows.exact _ _ _ _ (h L (by simp)), MNet.exact (L' :: Ls) _ fun M hM => h M (List.mem_cons_of_mem _ hM)⟩

/-- error of a machine sum of `k` numbers: at most `2 (k-1) (Σ|·| / 2^24 + 2^-100)` -/
theorem MSum.error {l : List ℝ} {v : ℝ} (h : MSum l v) : 1 ≤ l.length ∧ (l.length ≤ 2 ^ 22 →
    |v - l.sum| ≤ 2 * ((l.length : ℝ) - 1) * ((l.map abs).sum / 2 ^ 23 + 1 / 2 ^ 100)) := by
  induction h with
  | one a => simp
  | @add l₁ l₂ l a b v h₁ h₂ hp hr ih₁ ih₂ =>
    obtain ⟨n₁, e₁⟩ := ih₁; obtain ⟨n₂, e₂⟩ := ih₂
    have hl : l.length = l₁.length + l₂.length := by rw [hp.length_eq, List.length_append]
    refine ⟨by omega, fun hk => ?_⟩
    have e₁ := e₁ (by omega); have e₂ := e₂ (by omega)
    have hs : l.sum = l₁.sum + l₂.sum := by rw [hp.sum_eq, List.sum_append]
    have ha : (l.map abs).sum = (l₁.map abs).sum + (l₂.map abs).sum := by rw [(hp.map abs).sum_eq, List.map_append, List.sum_append]
    have pos : ∀ m : List ℝ, 0 ≤ (m.map abs).sum := fun m => List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨y, _, rfl⟩; exact abs_nonneg y)
    have le : ∀ m : List ℝ, |m.sum| ≤ (m.map abs).sum := by
      intro m; induction m with
      | nil => simp
      | cons y m ih => simp only [List.sum_cons, List.map_cons]; exact (abs_add_le _ _).trans (by linarith)
    set A₁ := (l₁.map abs).sum; set A₂ := (l₂.map abs).sum
    have p₁ := pos l₁; have p₂ := pos l₂; have q₁ := le l₁; have q₂ := le l₂
    have c₁ : (1:ℝ) ≤ l₁.length := by exact_mod_cast n₁
    have c₂ : (1:ℝ) ≤ l₂.length := by exact_mod_cast n₂
    have ck : ((l₁.length : ℝ) + l₂.length) ≤ 2 ^ 22 := by exact_mod_cast hl ▸ hk
    rw [hs, ha, hl]; push_cast
    generalize (l₁.length : ℝ) = k₁ at *; generalize (l₂.length : ℝ) = k₂ at *
    unfold Rnd at hr
    have hab : |a + b| ≤ (A₁ + A₂) + (2 * (k₁ - 1) * (A₁ / 2 ^ 23 + 1 / 2 ^ 100) + 2 * (k₂ - 1) * (A₂ / 2 ^ 23 + 1 / 2 ^ 100)) := by
      have : a + b = (l₁.sum + l₂.sum) + ((a - l₁.sum) + (b - l₂.sum)) := by ring
      rw [this]; refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add q₁ q₂)) ((abs_add_le _ _).trans (add_le_add e₁ e₂)))
    have hv : |v - (l₁.sum + l₂.sum)| ≤ |v - (a + b)| + (|a - l₁.sum| + |b - l₂.sum|) := by
      have : v - (l₁.sum + l₂.sum) = (v - (a + b)) + ((a - l₁.sum) + (b - l₂.sum)) := by ring
      rw [this]; exact (abs_add_le _ _).trans (add_le_add le_rfl (abs_add_le _ _))
    -- each partial error is at most (2 (k₁ + k₂ - 1) - 1 - tiny) times its share
    have t₁ : 2 * (k₁ - 1) * (A₁ / 2 ^ 23 + 1 / 2 ^ 100) ≤ 2 * (k₁ + k₂ - 2) * (A₁ / 2 ^ 23) + 2 * (k₁ - 1) * (1 / 2 ^ 100) := by nlinarith [mul_nonneg (sub_nonneg.2 c₂) (div_nonneg p₁ (by positivity : (0:ℝ) ≤ 2 ^ 23))]
    have t₂ : 2 * (k₂ - 1) * (A₂ / 2 ^ 23 + 1 / 2 ^ 100) ≤ 2 * (k₁ + k₂ - 2) * (A₂ / 2 ^ 23) + 2 * (k₂ - 1) * (1 / 2 ^ 100) := by nlinarith [mul_nonneg (sub_nonneg.2 c₁) (div_nonneg p₂ (by positivity : (0:ℝ) ≤ 2 ^ 23))]
    have hT : 2 * (k₁ + k₂ - 2) / 2 ^ 23 ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
    have hT0 : 0 ≤ 2 * (k₁ + k₂ - 2) := by linarith
    have B0 : 0 ≤ (A₁ + A₂) / 2 ^ 23 := by positivity
    have key : |a + b| / 2 ^ 23 ≤ (A₁ + A₂) / 2 ^ 23 + (2 * (k₁ + k₂ - 2) / 2 ^ 23) * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) := by
      rw [div_le_iff₀ (by positivity)]
      calc |a + b| ≤ _ := hab
        _ ≤ (A₁ + A₂) + 2 * (k₁ + k₂ - 2) * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) := by
            have : 2 * (k₁ + k₂ - 2) * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) = 2 * (k₁ + k₂ - 2) * (A₁ / 2 ^ 23) + 2 * (k₁ + k₂ - 2) * (A₂ / 2 ^ 23) + (2 * (k₁ - 1) * (1 / 2 ^ 100) + 2 * (k₂ - 1) * (1 / 2 ^ 100)) := by ring
            linarith
        _ = _ := by ring
    have key2 : (2 * (k₁ + k₂ - 2) / 2 ^ 23) * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) ≤ (A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100 :=
      mul_le_of_le_one_left (by positivity) hT
    have fin : 2 * (k₁ + k₂ - 1) * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) = 2 * (k₁ + k₂ - 2) * (A₁ / 2 ^ 23) + 2 * (k₁ + k₂ - 2) * (A₂ / 2 ^ 23) + (2 * (k₁ - 1) * (1 / 2 ^ 100) + 2 * (k₂ - 1) * (1 / 2 ^ 100)) + 2 * ((A₁ + A₂) / 2 ^ 23 + 1 / 2 ^ 100) := by ring
    rw [fin]; linarith

/-- error of one unit with `n` inputs of size at most `m`: `(2n+2) (|b| + Σ|w| m) / 2^s / 2^24 + 4 n / 2^126` -/
theorem MUnit.error {s : ℕ} {row : List ℤ} {b : ℤ} {x : List ℝ} {y : ℝ} (h : MUnit s row b x y) (hl : row.length = x.length)
    (hn : row.length < 2 ^ 22) :
    |y - unitR s row b x| ≤ (2 * row.length + 2) * (|(b : ℝ)| / 2 ^ s + ((prods s row x).map abs).sum) / 2 ^ 23 + 4 * row.length / 2 ^ 100 := by
  obtain ⟨p, hp, hs⟩ := h
  have lp : p.length = row.length := by rw [← hp.length_eq, prods, List.length_zipWith, hl, min_self]
  have e := (hs.error).2 (by simp; omega)
  simp only [List.length_cons, List.sum_cons, List.map_cons, lp] at e; push_cast at e
  -- compare the rounded products with the exact ones
  have cmp : ∀ (q r : List ℝ), List.Forall₂ Rnd q r → |r.sum - q.sum| ≤ (q.map abs).sum / 2 ^ 23 + q.length / 2 ^ 100 ∧ (r.map abs).sum ≤ (q.map abs).sum + (q.map abs).sum / 2 ^ 23 + q.length / 2 ^ 100 := by
    intro q r h; induction h with
    | nil => simp
    | @cons a c q r hac _ ih =>
      unfold Rnd at hac
      have : |c| ≤ |a| + |c - a| := by have := abs_add_le a (c - a); simpa using this
      have a0 := abs_nonneg a
      constructor
      · simp only [List.sum_cons, List.map_cons, List.length_cons]; push_cast
        have : c + r.sum - (a + q.sum) = (c - a) + (r.sum - q.sum) := by ring
        rw [this]; refine (abs_add_le _ _).trans ((add_le_add hac ih.1).trans (le_of_eq (by ring)))
      · simp only [List.sum_cons, List.map_cons, List.length_cons]; push_cast
        have h2 := ih.2; rw [add_div, add_div]; linarith
  obtain ⟨c₁, c₂⟩ := cmp _ _ hp
  have lq : (prods s row x).length = row.length := by rw [hp.length_eq, lp]
  rw [lq] at c₁ c₂
  set Q := ((prods s row x).map abs).sum
  have hQ0 : 0 ≤ Q := List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨y, _, rfl⟩; exact abs_nonneg y)
  have habs : |(b : ℝ) / 2 ^ s| = |(b : ℝ)| / 2 ^ s := by rw [abs_div, abs_of_pos (by positivity : (0:ℝ) < 2 ^ s)]
  rw [habs] at e
  have tri : |y - unitR s row b x| ≤ |y - ((b : ℝ) / 2 ^ s + p.sum)| + |p.sum - (prods s row x).sum| := by
    have : y - unitR s row b x = (y - ((b : ℝ) / 2 ^ s + p.sum)) + (p.sum - (prods s row x).sum) := by unfold unitR; ring
    rw [this]; exact abs_add_le _ _
  have hn' : (row.length : ℝ) ≤ 2 ^ 22 := by exact_mod_cast hn.le
  have hr0 : (0 : ℝ) ≤ row.length := by positivity
  generalize (row.length : ℝ) = n at *
  set β := |(b : ℝ)| / 2 ^ s
  have hβ : 0 ≤ β := by positivity
  have h2n : 2 * n / 2 ^ 23 ≤ 1 := by rw [div_le_one (by positivity)]; nlinarith
  have k₁ : 2 * n / 2 ^ 23 * (Q / 2 ^ 23) ≤ Q / 2 ^ 23 := mul_le_of_le_one_left (by positivity) h2n
  have k₂ : 2 * n / 2 ^ 23 * (n / 2 ^ 100) ≤ n / 2 ^ 100 := mul_le_of_le_one_left (by positivity) h2n
  have k₃ : 2 * (n + 1 - 1) * ((β + (p.map abs).sum) / 2 ^ 23 + 1 / 2 ^ 100) ≤
      2 * n * (β / 2 ^ 23) + 2 * n * (Q / 2 ^ 23) + Q / 2 ^ 23 + n / 2 ^ 100 + 2 * n / 2 ^ 100 := by
    have : 2 * (n + 1 - 1) * ((β + (p.map abs).sum) / 2 ^ 23 + 1 / 2 ^ 100) ≤ 2 * n * ((β + (Q + Q / 2 ^ 23 + n / 2 ^ 100)) / 2 ^ 23 + 1 / 2 ^ 100) := by
      rw [add_sub_cancel_right]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have := div_le_div_of_nonneg_right c₂ (by positivity : (0:ℝ) ≤ 2 ^ 23); rw [add_div, add_div]; linarith
    refine this.trans ?_
    have e1 : 2 * n * ((β + (Q + Q / 2 ^ 23 + n / 2 ^ 100)) / 2 ^ 23 + 1 / 2 ^ 100) = 2 * n * (β / 2 ^ 23) + 2 * n * (Q / 2 ^ 23) + 2 * n / 2 ^ 23 * (Q / 2 ^ 23) + 2 * n / 2 ^ 23 * (n / 2 ^ 100) + 2 * n / 2 ^ 100 := by ring
    rw [e1]; linarith
  have k₅ : (2 * n + 2) * (β + Q) / 2 ^ 23 = 2 * n * (β / 2 ^ 23) + 2 * (β / 2 ^ 23) + 2 * n * (Q / 2 ^ 23) + 2 * (Q / 2 ^ 23) := by ring
  have k₇ : 0 ≤ β / 2 ^ 23 := by positivity
  have k₈ : 4 * n / 2 ^ 100 = n / 2 ^ 100 + 2 * n / 2 ^ 100 + n / 2 ^ 100 := by ring
  rw [k₅, k₈]; linarith

end PR
