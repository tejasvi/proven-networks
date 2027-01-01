import PR.Measure

/-! A sharper volume bound: the part of a box between `-r` and an affine upper limit. -/

open MeasureTheory Set

namespace PR

/-- A box is a product of intervals. -/
theorem cube_eq_pi {d : ℕ} (c h : Fin d → ℝ) :
    cube c h = Set.univ.pi fun i => Set.Icc (c i - h i) (c i + h i) := by
  rw [cube_eq_Icc, ← Set.pi_univ_Icc]
  rfl

/-- One coordinate: on the interval `[c - h, c + h]` the positive part of `u * (x - c) / h` has mean `|u| / 4`. -/
theorem lintegral_ramp (u c h : ℝ) (hh : 0 < h) :
    ∫⁻ x in Set.Icc (c - h) (c + h), ENNReal.ofReal (u * ((x - c) / h)) =
      ENNReal.ofReal (|u| / 4) * ENNReal.ofReal (2 * h) := by
  have hcont : Continuous fun x : ℝ => max (u * ((x - c) / h)) 0 := by fun_prop
  have h1 : ∀ x : ℝ, ENNReal.ofReal (u * ((x - c) / h)) = ENNReal.ofReal (max (u * ((x - c) / h)) 0) := by
    intro x
    rcases le_total (u * ((x - c) / h)) 0 with hx | hx
    · rw [max_eq_right hx, ENNReal.ofReal_of_nonpos hx, ENNReal.ofReal_zero]
    · rw [max_eq_left hx]
  have hlin : ∀ a b : ℝ, ∫ x in a..b, u * ((x - c) / h) = u * (((b ^ 2 - a ^ 2) / 2 - (b - a) * c) / h) := by
    intro a b
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_div,
      intervalIntegral.integral_sub (by simp) (by simp), integral_id, intervalIntegral.integral_const,
      smul_eq_mul]
  have hval : ∫ x in (c - h)..(c + h), max (u * ((x - c) / h)) 0 = |u| / 4 * (2 * h) := by
    rw [← intervalIntegral.integral_add_adjacent_intervals (hcont.intervalIntegrable (c - h) c)
      (hcont.intervalIntegrable c (c + h))]
    rcases le_total 0 u with hu | hu
    · have e1 : ∫ x in (c - h)..c, max (u * ((x - c) / h)) 0 = ∫ x in (c - h)..c, (0 : ℝ) := by
        refine intervalIntegral.integral_congr fun x hx => ?_
        rw [Set.uIcc_of_le (by linarith)] at hx
        exact max_eq_right (mul_nonpos_of_nonneg_of_nonpos hu
          (div_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) hh.le))
      have e2 : ∫ x in c..(c + h), max (u * ((x - c) / h)) 0 = ∫ x in c..(c + h), u * ((x - c) / h) := by
        refine intervalIntegral.integral_congr fun x hx => ?_
        rw [Set.uIcc_of_le (by linarith)] at hx
        exact max_eq_left (mul_nonneg hu (div_nonneg (by linarith [hx.1]) hh.le))
      rw [e1, e2, hlin, intervalIntegral.integral_const, abs_of_nonneg hu]
      field_simp
      ring
    · have e1 : ∫ x in (c - h)..c, max (u * ((x - c) / h)) 0 = ∫ x in (c - h)..c, u * ((x - c) / h) := by
        refine intervalIntegral.integral_congr fun x hx => ?_
        rw [Set.uIcc_of_le (by linarith)] at hx
        exact max_eq_left (mul_nonneg_of_nonpos_of_nonpos hu
          (div_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) hh.le))
      have e2 : ∫ x in c..(c + h), max (u * ((x - c) / h)) 0 = ∫ x in c..(c + h), (0 : ℝ) := by
        refine intervalIntegral.integral_congr fun x hx => ?_
        rw [Set.uIcc_of_le (by linarith)] at hx
        exact max_eq_right (mul_nonpos_of_nonpos_of_nonneg hu
          (div_nonneg (by linarith [hx.1]) hh.le))
      rw [e1, e2, hlin, intervalIntegral.integral_const, abs_of_nonpos hu]
      field_simp
      ring
  simp only [h1]
  rw [← ENNReal.ofReal_mul (by positivity), ← hval, intervalIntegral.integral_of_le (by linarith),
    ← integral_Icc_eq_integral_Ioc]
  exact (ofReal_integral_eq_lintegral_ofReal (hcont.integrableOn_Icc)
    (Filter.Eventually.of_forall fun x => le_max_right _ _)).symm

/-- The same mean over a box, for a function of one coordinate. -/
theorem lintegral_cube_ramp {n : ℕ} (c h : Fin n → ℝ) (hh : ∀ i, 0 < h i) (u : ℝ) (k : Fin n) :
    ∫⁻ y in cube c h, ENNReal.ofReal (u * ((y k - c k) / h k)) =
      ENNReal.ofReal (|u| / 4) * volume (cube c h) := by
  have hf : Measurable fun z : ℝ => ENNReal.ofReal (u * ((z - c k) / h k)) := by fun_prop
  have hmap : ∫⁻ y in cube c h, ENNReal.ofReal (u * ((y k - c k) / h k)) =
      ∫⁻ z, ENNReal.ofReal (u * ((z - c k) / h k))
        ∂((volume.restrict (cube c h)).map (Function.eval k)) :=
    (lintegral_map hf (measurable_pi_apply k)).symm
  have hprod : ∏ j ∈ Finset.univ.erase k,
      (volume.restrict (Set.Icc (c j - h j) (c j + h j))) Set.univ =
      ∏ j ∈ Finset.univ.erase k, ENNReal.ofReal (2 * h j) := by
    refine Finset.prod_congr rfl fun j _ => ?_
    rw [Measure.restrict_apply_univ, Real.volume_Icc]
    congr 1
    ring
  rw [hmap, volume_cube, cube_eq_pi, volume_pi, Measure.restrict_pi_pi, Measure.pi_map_eval,
    lintegral_smul_measure, lintegral_ramp u (c k) (h k) (hh k),
    ← Finset.mul_prod_erase Finset.univ (fun i => ENNReal.ofReal (2 * h i)) (Finset.mem_univ k),
    hprod, smul_eq_mul]
  ring

/-- In the box's own coordinates `ξ k = (x k - c k) / h k`: the set where `-r ≤ q + Σ g k ξ k ≤ u₀ + Σ u k ξ k`, with an
upper limit that does not depend on axis `i`, has at most the share `(u₀⁺ + r + Σ |u k| / 4) / (2 |g i|)` of the volume. -/
theorem volume_strip_le {d : ℕ} (c h : Fin d → ℝ) (hh : ∀ i, 0 < h i) (q r u₀ : ℝ) (g u : Fin d → ℝ) (i : Fin d)
    (hi : g i ≠ 0) (hr : 0 ≤ r) (hu : u i = 0) :
    volume {x | x ∈ cube c h ∧ -r ≤ q + ∑ k, g k * ((x k - c k) / h k) ∧
        q + ∑ k, g k * ((x k - c k) / h k) ≤ u₀ + ∑ k, u k * ((x k - c k) / h k)} ≤
      ENNReal.ofReal ((max u₀ 0 + r + (∑ k, |u k|) / 4) / (2 * |g i|)) * volume (cube c h) := by
  obtain _ | n := d
  · exact i.elim0
  have hA : MeasurableSet {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ -r ≤ q + ∑ k, g k * ((x k - c k) / h k) ∧
      q + ∑ k, g k * ((x k - c k) / h k) ≤ u₀ + ∑ k, u k * ((x k - c k) / h k)} := by
    have h1 : MeasurableSet {x : Fin (n + 1) → ℝ | -r ≤ q + ∑ k, g k * ((x k - c k) / h k)} :=
      (isClosed_le continuous_const (by fun_prop)).measurableSet
    have h2 : MeasurableSet {x : Fin (n + 1) → ℝ |
        q + ∑ k, g k * ((x k - c k) / h k) ≤ u₀ + ∑ k, u k * ((x k - c k) / h k)} :=
      (isClosed_le (by fun_prop) (by fun_prop)).measurableSet
    exact (measurableSet_cube c h).inter (h1.inter h2)
  have hgi : 0 < |g i| := abs_pos.2 hi
  have hκ : 0 ≤ h i / |g i| := div_nonneg (hh i).le hgi.le
  have ha : 0 ≤ max u₀ 0 + r := add_nonneg (le_max_right _ _) hr
  -- split off coordinate `i`
  have hem := (volume_preserving_piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm
  rw [← hem.measure_preimage_equiv, Measure.volume_eq_prod,
    Measure.prod_apply_symm (hem.measurable hA)]
  -- for fixed other coordinates `y`, coordinate `i` lies in an interval of length `(U y + r) * h i / |g i|`
  have hsec : ∀ y : Fin n → ℝ,
      volume ((fun x : ℝ => (x, y)) ⁻¹'
        ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm ⁻¹'
          {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ -r ≤ q + ∑ k, g k * ((x k - c k) / h k) ∧
            q + ∑ k, g k * ((x k - c k) / h k) ≤ u₀ + ∑ k, u k * ((x k - c k) / h k)})) ≤
      (cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))).indicator
        (fun y => ENNReal.ofReal (h i / |g i|) * (ENNReal.ofReal (max u₀ 0 + r) +
          ∑ j, ENNReal.ofReal
            (u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j))))) y := by
    intro y
    have hmem : ∀ x : ℝ, x ∈ ((fun x : ℝ => (x, y)) ⁻¹'
        ((MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => ℝ) i).symm ⁻¹'
          {x : Fin (n + 1) → ℝ | x ∈ cube c h ∧ -r ≤ q + ∑ k, g k * ((x k - c k) / h k) ∧
            q + ∑ k, g k * ((x k - c k) / h k) ≤ u₀ + ∑ k, u k * ((x k - c k) / h k)})) →
        (i.insertNth x y : Fin (n + 1) → ℝ) ∈ cube c h ∧
          -r ≤ q + ∑ k, g k * (((i.insertNth x y : Fin (n + 1) → ℝ) k - c k) / h k) ∧
          q + ∑ k, g k * (((i.insertNth x y : Fin (n + 1) → ℝ) k - c k) / h k) ≤
            u₀ + ∑ k, u k * (((i.insertNth x y : Fin (n + 1) → ℝ) k - c k) / h k) :=
      fun x hx => hx
    by_cases hy : y ∈ cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))
    · rw [Set.indicator_of_mem hy]
      set s := q + ∑ j, g (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j)) with hs
      set Z := ∑ j, u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j)) with hZ
      -- the interval
      refine (measure_mono fun x hx => ?_).trans ((volume_line_le (s - (u₀ + Z - r) / 2)
        (g i) (c i) (h i) ((u₀ + Z + r) / 2) hi (hh i)).trans ?_)
      · obtain ⟨-, hx1, hx2⟩ := hmem x hx
        rw [Fin.sum_univ_succAbove _ i] at hx1 hx2
        rw [Fin.sum_univ_succAbove (fun k => u k * _) i] at hx2
        simp only [Fin.insertNth_apply_same, Fin.insertNth_apply_succAbove, hu, zero_mul, zero_add]
          at hx1 hx2
        change |s - (u₀ + Z - r) / 2 + g i * ((x - c i) / h i)| ≤ (u₀ + Z + r) / 2
        rw [abs_le]
        constructor <;> linarith
      · -- its length, term by term
        have hsum : ENNReal.ofReal Z ≤ ∑ j, ENNReal.ofReal
            (u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j))) :=
          Finset.le_sum_of_subadditive ENNReal.ofReal ENNReal.ofReal_zero.le
            (fun _ _ => ENNReal.ofReal_add_le) _ _
        calc ENNReal.ofReal (2 * ((u₀ + Z + r) / 2 * h i / |g i|))
            = ENNReal.ofReal (h i / |g i| * (u₀ + Z + r)) := by
              congr 1
              ring
          _ ≤ ENNReal.ofReal (h i / |g i| * ((max u₀ 0 + r) + Z)) := by
              refine ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_left ?_ hκ)
              linarith [le_max_left u₀ 0]
          _ = ENNReal.ofReal (h i / |g i|) * ENNReal.ofReal ((max u₀ 0 + r) + Z) :=
              ENNReal.ofReal_mul hκ
          _ ≤ _ := by
              gcongr
              exact ENNReal.ofReal_add_le.trans (add_le_add_right hsum _)
    · rw [Set.indicator_of_notMem hy]
      refine le_of_eq (measure_mono_null (fun x hx => ?_) measure_empty)
      refine hy fun j => ?_
      have hx1 := (hmem x hx).1 (i.succAbove j)
      simpa only [Fin.insertNth_apply_succAbove] using hx1
  -- integrate over the remaining box
  have hterm : ∀ j : Fin n, Measurable fun y : Fin n → ℝ => ENNReal.ofReal
      (u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j))) := by
    intro j
    fun_prop
  have hterms : Measurable fun y : Fin n → ℝ => ENNReal.ofReal (max u₀ 0 + r) + ∑ j, ENNReal.ofReal
      (u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j))) :=
    measurable_const.add (Finset.measurable_fun_sum _ fun j _ => hterm j)
  refine (lintegral_mono hsec).trans (le_of_eq ?_)
  rw [lintegral_indicator (measurableSet_cube _ _), lintegral_const_mul _ hterms,
    lintegral_add_left measurable_const, setLIntegral_const,
    lintegral_finsetSum _ (fun j _ => hterm j)]
  have hint : ∀ j : Fin n, ∫⁻ y in cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j)),
      ENNReal.ofReal (u (i.succAbove j) * ((y j - c (i.succAbove j)) / h (i.succAbove j))) =
      ENNReal.ofReal (|u (i.succAbove j)| / 4) *
        volume (cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))) := fun j =>
    lintegral_cube_ramp (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))
      (fun j => hh (i.succAbove j)) (u (i.succAbove j)) j
  simp only [hint]
  have hvol : volume (cube c h) = ENNReal.ofReal (2 * h i) *
      volume (cube (fun j => c (i.succAbove j)) (fun j => h (i.succAbove j))) := by
    rw [volume_cube, volume_cube, Fin.prod_univ_succAbove _ i]
  have habs : ∑ k, |u k| = ∑ j : Fin n, |u (i.succAbove j)| := by
    rw [Fin.sum_univ_succAbove _ i, hu, abs_zero, zero_add]
  rw [← Finset.sum_mul, ← add_mul, ← ENNReal.ofReal_sum_of_nonneg (fun j _ => by positivity),
    ← ENNReal.ofReal_add ha (Finset.sum_nonneg fun j _ => by positivity), ← mul_assoc,
    ← ENNReal.ofReal_mul hκ, hvol, ← mul_assoc, ← ENNReal.ofReal_mul (by positivity), habs,
    ← Finset.sum_div]
  congr 2
  field_simp

end PR
