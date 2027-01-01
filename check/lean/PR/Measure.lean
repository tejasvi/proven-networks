import Mathlib

/-! Volume lemmas for boxes given by centre and half-width. `S` is an arbitrary set (no measurability assumed). -/

open MeasureTheory Set

namespace PR

/-- The box with centre `c` and half-widths `h`. -/
def cube {d : ℕ} (c h : Fin d → ℝ) : Set (Fin d → ℝ) := {x | ∀ i, |x i - c i| ≤ h i}

/-- A box is an order interval. -/
theorem cube_eq_Icc {d : ℕ} (c h : Fin d → ℝ) : cube c h = Set.Icc (c - h) (c + h) := by
  ext x
  constructor
  · intro H
    exact ⟨fun i => by have := (abs_le.1 (H i)).1; simp only [Pi.sub_apply]; linarith,
      fun i => by have := (abs_le.1 (H i)).2; simp only [Pi.add_apply]; linarith⟩
  · rintro ⟨H1, H2⟩ i
    have h1 := H1 i
    have h2 := H2 i
    simp only [Pi.sub_apply] at h1
    simp only [Pi.add_apply] at h2
    exact abs_le.2 ⟨by linarith, by linarith⟩

/-- A box is measurable. -/
theorem measurableSet_cube {d : ℕ} (c h : Fin d → ℝ) : MeasurableSet (cube c h) := by
  rw [cube_eq_Icc]
  exact measurableSet_Icc

/-- The volume of a box is the product of its side lengths. -/
theorem volume_cube {d : ℕ} (c h : Fin d → ℝ) :
    volume (cube c h) = ∏ i, ENNReal.ofReal (2 * h i) := by
  rw [cube_eq_Icc, Real.volume_Icc_pi]
  refine Finset.prod_congr rfl fun i _ => ?_
  congr 1
  simp only [Pi.sub_apply, Pi.add_apply]
  ring

/-- One coordinate: `|s + a * ((x - c) / h)| ≤ t` puts `x` into an interval of half-width `t * h / |a|`. -/
theorem volume_line_le (s a c h t : ℝ) (ha : a ≠ 0) (hh : 0 < h) :
    volume {x : ℝ | |s + a * ((x - c) / h)| ≤ t} ≤ ENNReal.ofReal (2 * (t * h / |a|)) := by
  have hsub : {x : ℝ | |s + a * ((x - c) / h)| ≤ t} ⊆
      Metric.closedBall (c - h * (s / a)) (t * h / |a|) := by
    intro x hx
    have hx' : |s + a * ((x - c) / h)| ≤ t := hx
    have h1 : (x - (c - h * (s / a))) * a = (s + a * ((x - c) / h)) * h := by
      field_simp
      ring
    rw [Metric.mem_closedBall, Real.dist_eq, le_div_iff₀ (abs_pos.2 ha), ← abs_mul, h1, abs_mul,
      abs_of_pos hh]
    exact mul_le_mul_of_nonneg_right hx' hh.le
  exact (measure_mono hsub).trans (le_of_eq (Real.volume_closedBall _ _))

/-- Cutting a box in the middle along axis `k`: the volume of any set in it is at most the sum over the two halves. -/
theorem volume_split_le {d : ℕ} (S : Set (Fin d → ℝ)) (c h : Fin d → ℝ) (k : Fin d) :
    volume (S ∩ cube c h) ≤
      volume (S ∩ cube (Function.update c k (c k - h k / 2)) (Function.update h k (h k / 2))) +
      volume (S ∩ cube (Function.update c k (c k + h k / 2)) (Function.update h k (h k / 2))) := by
  refine le_trans (measure_mono ?_) (measure_union_le _ _)
  rintro x ⟨hxS, hx⟩
  have hk := abs_le.1 (hx k)
  rcases le_total (x k) (c k) with hle | hle
  · refine Or.inl ⟨hxS, fun j => ?_⟩
    rcases eq_or_ne j k with rfl | hj
    · simp only [Function.update_self]
      exact abs_le.2 ⟨by linarith [hk.1], by linarith⟩
    · simp only [Function.update_of_ne hj]
      exact hx j
  · refine Or.inr ⟨hxS, fun j => ?_⟩
    rcases eq_or_ne j k with rfl | hj
    · simp only [Function.update_self]
      exact abs_le.2 ⟨by linarith, by linarith [hk.2]⟩
    · simp only [Function.update_of_ne hj]
      exact hx j

/-- Each half has half the volume. `c'` is arbitrary since volume does not depend on the centre. -/
theorem volume_half {d : ℕ} (c c' h : Fin d → ℝ) (k : Fin d) (hk : 0 ≤ h k) :
    volume (cube c' (Function.update h k (h k / 2))) = volume (cube c h) / 2 := by
  have _ := hk -- not needed: for `h k < 0` both sides are `0`
  have h1 : ENNReal.ofReal (2 * (h k / 2)) = ENNReal.ofReal (2 * h k) / 2 := by
    rw [show 2 * (h k / 2) = 2 * h k / 2 by ring, ENNReal.ofReal_div_of_pos two_pos,
      ENNReal.ofReal_ofNat]
  have h2 : ∏ i ∈ Finset.univ.erase k, ENNReal.ofReal (2 * Function.update h k (h k / 2) i) =
      ∏ i ∈ Finset.univ.erase k, ENNReal.ofReal (2 * h i) := by
    refine Finset.prod_congr rfl fun i hi => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]
  rw [volume_cube, volume_cube,
    ← Finset.mul_prod_erase Finset.univ
      (fun i => ENNReal.ofReal (2 * Function.update h k (h k / 2) i)) (Finset.mem_univ k),
    ← Finset.mul_prod_erase Finset.univ (fun i => ENNReal.ofReal (2 * h i)) (Finset.mem_univ k)]
  simp only [Function.update_self]
  rw [h2, h1, ENNReal.mul_div_right_comm]

/-- The part of a box where an affine function (in the box's own coordinates `(x k - c k) / h k`) is small. -/
theorem volume_slab_le {d : ℕ} (c h : Fin d → ℝ) (hh : ∀ i, 0 < h i) (q t : ℝ) (g : Fin d → ℝ) (i : Fin d)
    (hi : g i ≠ 0) (ht : 0 ≤ t) :
    volume {x | x ∈ cube c h ∧ |q + ∑ k, g k * ((x k - c k) / h k)| ≤ t} ≤
      ENNReal.ofReal (t / |g i|) * volume (cube c h) := by
  obtain _ | n := d
  · exact i.elim0
  have hslab : MeasurableSet {x : Fin (n + 1) → ℝ | |q + ∑ k, g k * ((x k - c k) / h k)| ≤ t} :=
    (isClosed_le (by fun_prop) continuous_const).measurableSet
  have hA : MeasurableSet
      {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ |q + ∑ k, g k * ((x k - c k) / h k)| ≤ t} :=
    (measurableSet_cube c h).inter hslab
  -- split off coordinate `i`
  have hem := (volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm
  rw [← hem.measure_preimage_equiv, Measure.volume_eq_prod,
    Measure.prod_apply_symm (hem.measurable hA)]
  -- for fixed other coordinates `y`, coordinate `i` lies in an interval of half-width `t * h i / |g i|`
  have hsec : ∀ y : Fin n → ℝ,
      volume ((fun x : ℝ => (x, y)) ⁻¹'
        ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm ⁻¹'
          {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ |q + ∑ k, g k * ((x k - c k) / h k)| ≤ t})) ≤
      (cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))).indicator
        (fun _ => ENNReal.ofReal (2 * (t * h i / |g i|))) y := by
    intro y
    have hmem : ∀ x : ℝ, x ∈ ((fun x : ℝ => (x, y)) ⁻¹'
        ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm ⁻¹'
          {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ |q + ∑ k, g k * ((x k - c k) / h k)| ≤ t})) →
        (i.insertNth x y : Fin (n + 1) → ℝ) ∈ cube c h ∧
          |q + ∑ k, g k * (((i.insertNth x y : Fin (n + 1) → ℝ) k - c k) / h k)| ≤ t :=
      fun x hx => hx
    by_cases hy : y ∈ cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))
    · rw [Set.indicator_of_mem hy]
      refine (measure_mono fun x hx => ?_).trans (volume_line_le
        (q + ∑ j, g (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j)))
        (g i) (c i) (h i) t hi (hh i))
      have hx2 := (hmem x hx).2
      rw [Fin.sum_univ_succAbove _ i] at hx2
      simp only [Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove] at hx2
      change |_| ≤ t
      convert hx2 using 2
      ring
    · rw [Set.indicator_of_notMem hy]
      refine le_of_eq (measure_mono_null (fun x hx => ?_) measure_empty)
      refine hy fun j => ?_
      have hx1 := (hmem x hx).1 (i.succAbove j)
      simpa only [Fin.insertNth_apply_succAbove] using hx1
  refine (lintegral_mono hsec).trans ?_
  rw [lintegral_indicator_const (measurableSet_cube _ _), volume_cube, volume_cube,
    Fin.prod_univ_succAbove _ i, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity)]
  refine le_of_eq ?_
  congr 2
  ring

end PR
