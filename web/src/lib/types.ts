export type Mode = 'read' | 'device' | 'both';
export type ModelKey = 'baseline' | 'variation_aware';
export type Difficulty = 'easy' | 'normal' | 'hard';

export interface ModelSpec {
  g_min_ms: number;
  g_max_ms: number;
  levels: number;
  span_ms: number;
  step_ms: number;
  deviation_levels_pct: number[];
  read_voltage_example_v: number;
  deviation_definition: string;
}

export interface ModelLayerJson {
  name: string;
  in_dim: number;
  out_dim: number;
  w_ref: number;
  bias: number[];
  weights: number[];
}

export interface ModelJson {
  label: string;
  description: string;
  layers: ModelLayerJson[];
}

export interface ModelsFile {
  spec: ModelSpec;
  models: Record<ModelKey, ModelJson>;
}

export interface TrainingInfo {
  variant: string;
  seed: number;
  best_epoch: number;
  best_clean_memristor_val_accuracy: number;
  epochs_run: number;
  elapsed_seconds: number;
  robust_training: {
    enabled: boolean;
    read_std_pct: number;
    device_std_pct: number;
    device_noise_persistence: string;
    read_noise_persistence: string;
  };
}

export interface HistoryEntry {
  epoch: number;
  train_loss: number;
  float_val_accuracy: number;
  clean_memristor_val_accuracy: number;
  selection_accuracy: number;
  learning_rate: number;
  is_best: boolean;
}

export interface ManifestFile {
  generated_at: string;
  project: { name: string; disclaimer: string; provisional_notice: string };
  version: string;
  fingerprint: string;
  engine: string;
  disclaimer: string;
  config: {
    seed: number;
    memristor: {
      g_min_ms: number;
      g_max_ms: number;
      quantization_levels: number;
      deviation_levels_pct: number[];
      read_voltage_v: number;
      deviation_definition: string;
    };
    training: {
      epochs: number;
      batch_size: number;
      learning_rate: number;
      variation_aware_read_std_pct: number;
      variation_aware_device_std_pct: number;
    };
    exp1: { primary_chip_repeats: number; compare_chips: number };
    exp2: { chips: number; decision_trials: number; max_reads: number };
    exp3: { chips: number; repeats: number; images_per_difficulty: number };
    exp4: { decision_trials: number; max_reads: number; sigma_multiplier: number };
    recommendation: Record<string, unknown>;
    [key: string]: unknown;
  };
  data: {
    sizes: { train: number; validation: number; test: number };
    label_counts: Record<string, number[]>;
    split_seed: number;
    policy: string;
    train_validation_index_overlap: number;
    hashes: Record<string, string>;
  };
  training: {
    plain: TrainingInfo;
    variation_aware: TrainingInfo;
    histories: Record<string, HistoryEntry[]>;
    data: { train: number; validation: number };
    config: Record<string, unknown>;
    note: string;
  };
  test_metrics: {
    split: string;
    plain_float_accuracy: number;
    baseline_memristor_clean_accuracy: number;
    variation_aware_memristor_clean_accuracy: number;
    quantization_accuracy_gap_pp: number;
    variation_aware_vs_baseline_clean_gap_pp: number;
    note: string;
  };
  web_parity: { fixture_cases: number; reads_per_case: number; tolerance: Record<string, number>; note: string };
  files: Record<string, string>;
  figures: string[];
  results_artifacts: Record<string, string>;
}

export interface Exp1Condition {
  condition_id: string;
  mode: Mode;
  level_pct: number;
  read_sd_pct: number;
  device_sd_pct: number;
  accuracy_read_mean: number;
  accuracy_first_read: number;
  accuracy_majority_10: number;
  flip_rate: number;
  mean_margin: number;
  repeat_margin_sd_pooled: number;
  chip_accuracy_mean: number;
  chip_majority_accuracy: number;
  chip_disagreement_rate: number;
  device_clipped_cells_primary: number;
  device_clipped_pct_primary: number;
  read_expected_clipped_cells_per_read_primary: number;
  read_expected_clipped_pct_per_read_primary: number;
}

export interface Exp1Block {
  title: string;
  description: string;
  split_used: string;
  definitions: Record<string, string>;
  conditions: Exp1Condition[];
  caveat: string;
}

export interface MethodMetrics {
  accuracy: number;
  flip_rate: number;
  mean_reads: number;
  accuracy_per_read: number | null;
  chip_disagreement_rate: number;
  chip_representative_accuracy?: number;
  chip_majority_accuracy?: number;
}

export interface Exp2Condition {
  condition_id: string;
  mode: Mode;
  level_pct: number;
  adaptive_threshold: number;
  methods: Record<string, MethodMetrics>;
}

export interface Exp2Block {
  title: string;
  description: string;
  split_used: string;
  chips: number;
  decision_trials: number;
  max_reads: number;
  methods: Record<string, string>;
  definitions: Record<string, string>;
  conditions: Exp2Condition[];
  caveat: string;
}

export interface EvidenceItem {
  method: string;
  baseline: string;
  accuracy: number;
  baseline_accuracy: number;
  accuracy_gain_pp: number;
  flip_rate: number;
  baseline_flip_rate: number;
  flip_reduction_pp: number;
  mean_reads: number;
  baseline_mean_reads: number;
  chip_disagreement_rate: number;
  baseline_chip_disagreement_rate: number;
  evidence_supports_primary?: boolean;
}

export interface Recommendation {
  mode: Mode;
  level_pct: number;
  condition_id: string;
  diagnosis: 'stable' | 'read_dominant' | 'chip_dominant' | 'mixed';
  diagnosis_ko: string;
  diagnosis_summary_ko: string;
  gauge_pct_of_total: number;
  shares_of_gauge: { repeat: number; chip: number; interaction: number; chip_related: number };
  thresholds_used: { gauge_pct_significance: number; dominant_share: number; mixed_share: number };
  recommended_primary: string;
  candidate_methods: string[];
  rationale_ko: string;
  evidence_condition: string | null;
  evidence: EvidenceItem[];
  evidence_note_ko: string;
  evidence_supports_primary: boolean | null;
  adoption_rule_ko: string;
  disclaimer_ko: string;
}

export interface DifficultyMetrics {
  n_images: number;
  first_read_accuracy: number;
  majority_accuracy: number;
  flip_rate_within_chip: number;
  chip_disagreement_rate: number;
  mean_margin: number;
  repeat_margin_sd_pooled: number;
}

export interface VarianceComponents {
  image: number;
  chip: number;
  interaction: number;
  repeat: number;
  gauge: number;
  total: number;
}

export interface GaugeCore {
  design: { n_images: number; n_chips: number; n_repeats: number; n_observations: number };
  grand_mean_margin: number;
  variance_components: VarianceComponents;
  sigma: { image: number; chip: number; interaction: number; chip_related: number; repeat: number; gauge: number; total: number };
  percent_contribution: VarianceComponents;
  percent_study_variation_gauge: number;
  shares_of_gauge: { repeat: number; chip: number; interaction: number; chip_related: number };
  distinct_categories_ndc: number | null;
  capability_index_snr: number | null;
  negative_raw_estimates: string[];
  judgment_metrics: {
    flip_rate_within_chip: number;
    flip_definition: string;
    within_repeat_margin_sd_pooled: number;
    chip_disagreement_rate_chip_majority: number;
    chip_disagreement_rate_first_read: number;
    chip_disagreement_definition: string;
    pooled_first_read_accuracy: number;
    pooled_chip_majority_accuracy: number;
  };
  kappa: {
    within_chip: {
      mean_fleiss_kappa: number | null;
      min_chip_kappa: number | null;
      max_chip_kappa: number | null;
      n_chips_defined: number;
      interpretation: string;
      interpretation_ko: string;
    };
    between_chip: {
      fleiss_kappa: { kappa: number | null; interpretation?: string; interpretation_ko?: string; reason?: string | null; p_bar?: number | null; p_e?: number | null };
      pairwise_cohen: {
        kappa: number | null;
        min_kappa: number | null;
        max_kappa: number | null;
        mean_raw_agreement: number | null;
        n_pairs?: number;
        n_defined_pairs?: number;
        interpretation?: string;
        interpretation_ko?: string;
      };
    };
    against_truth: {
      mean_cohen_kappa: number | null;
      min_chip_kappa: number | null;
      max_chip_kappa: number | null;
      n_chips_defined?: number;
      pooled_majority_accuracy: number;
      first_read_accuracy?: number;
    };
  };
  difficulty_breakdown: Record<Difficulty, DifficultyMetrics>;
  clipping: {
    device_clipped_cells_sum: number;
    device_clipped_pct_mean: number;
    read_expected_clipped_cells_per_read_mean: number;
    note: string;
  };
}

export interface Exp3Condition extends GaugeCore {
  condition_id: string;
  mode: Mode;
  level_pct: number;
  read_sd_pct: number;
  device_sd_pct: number;
  recommendation: Recommendation;
}

export interface Exp4MethodMetrics extends MethodMetrics {
  mean_extra_reads: number;
  overread_rate: number;
  max_reads_share: number;
  mean_reads_on_correct: number | null;
  mean_reads_on_incorrect: number | null;
  n_decisions: number;
  accuracy_gain_vs_fixed1_pp: number;
  flip_reduction_vs_fixed1_pp: number;
}

export interface Exp4Condition {
  condition_id: string;
  mode: Mode;
  level_pct: number;
  sigma_repeat_from_exp3: number;
  sigma_multiplier: number;
  three_sigma_threshold: number;
  validation_tuned_threshold: number;
  methods: Record<string, Exp4MethodMetrics>;
}

export interface Exp4Block {
  title: string;
  description: string;
  split_used: string;
  sigma_source: string;
  max_reads: number;
  decision_trials: number;
  stopping_rule: string;
  definitions: Record<string, string>;
  limitations: string[];
  conditions: Exp4Condition[];
  caveat: string;
}

export interface BlindDiagnostics {
  variance_components: VarianceComponents;
  sigma: GaugeCore['sigma'];
  percent_contribution: VarianceComponents;
  percent_study_variation_gauge: number;
  shares_of_gauge: GaugeCore['shares_of_gauge'];
  distinct_categories_ndc: number | null;
  capability_index_snr: number | null;
  judgment_metrics: GaugeCore['judgment_metrics'];
  kappa_summary: {
    within_chip_mean_fleiss_kappa: number | null;
    between_chip_fleiss_kappa: number | null;
    between_chip_pairwise_cohen_kappa: number | null;
    against_truth_mean_cohen_kappa: number | null;
    pooled_chip_majority_accuracy: number;
  };
  difficulty_breakdown: Record<Difficulty, DifficultyMetrics>;
}

export interface BlindCase {
  case_id: number;
  design: GaugeCore['design'];
  diagnostic_features: { feature_names: string[]; values: number[] };
  diagnostics: BlindDiagnostics;
  true_mode: Mode;
  true_level_pct: number;
  true_condition_id: string;
  true_relative_size: 'low' | 'medium' | 'high';
  auto_predicted_mode: Mode;
  auto_predicted_level_pct: number;
  auto_predicted_relative_size: 'low' | 'medium' | 'high';
  auto_mode_correct: boolean;
  auto_level_correct: boolean;
  auto_relative_size_correct: boolean;
}

export interface BlindBlock {
  n_cases: number;
  accuracy_mode: number;
  accuracy_level_exact: number;
  accuracy_relative_size: number;
  accuracy_condition_exact: number;
  relative_size_bins: Record<string, string>;
  automated_classifier: Record<string, unknown>;
  human_blind_test: { performed: boolean; note: string };
  limitations: string[];
  cases: BlindCase[];
}

export interface Exp3Block {
  title: string;
  description: string;
  split_used: string;
  design: GaugeCore['design'];
  selection: Record<string, unknown>;
  default_condition: string;
  methods: Record<string, string>;
  kappa_limitations: string[];
  conditions: Exp3Condition[];
  caveat: string;
}

export interface ExperimentsFile {
  generated_at: string;
  threshold_tuning: {
    split_used: string;
    validation_image_limit: number;
    selection_rule: string;
    conditions: Array<{
      condition_id: string;
      mode: Mode;
      level_pct: number;
      selected_threshold: number;
      validation_accuracy: number;
      validation_mean_reads: number;
      validation_image_count: number;
    }>;
  };
  exp1: Exp1Block;
  exp2: Exp2Block;
  exp3: Exp3Block;
  exp4: Exp4Block;
  blind: BlindBlock;
  exp5: { status: string; provisional_nonlinearity_values: number[]; note: string };
}

export interface GaugeImage {
  image_id: number;
  difficulty: Difficulty;
  true_label: number;
  clean_margin: number;
  clean_top1: number;
  clean_top2: number;
  validation_pos: number;
  pixels: number[];
}

export interface GaugeImagesFile {
  split: string;
  selection: Record<string, unknown>;
  images: GaugeImage[];
}

export interface ChipLabChipStats {
  chip_id: number;
  label: string;
  device_std_pct: number;
  realized_offset_mean_pct: number;
  realized_offset_sd_pct: number;
  realized_abs_offset_mean_pct: number;
  device_clipped_cells: number;
  total_cells: number;
  device_clipped_pct: number;
  expected_read_clipped_cells_per_read: number;
}

export interface ChipLabScenario {
  condition_id: string;
  mode: Mode;
  level_pct: number;
  read_sd_pct: number;
  device_sd_pct: number;
  shape: [number, number, number];
  chip_majority_shape: [number, number];
  pred: number[];
  margin: number[];
  top1_prob: number[];
  chip_majority: number[];
  chip_unanimity_rate: number;
  chip_disagreement_rate: number;
  chips: ChipLabChipStats[];
}

export interface ChipLabFile {
  description: string;
  index_order: string;
  n_chips: number;
  n_images: number;
  repeats: number;
  chip_names: string[];
  scenarios: ChipLabScenario[];
}

export interface ParityRead {
  top1: number;
  top2: number;
  s1: number;
  s2: number;
  margin: number;
  probs: number[];
  logits: number[];
}

export interface ParityCase {
  id: string;
  model: ModelKey;
  image_id: number;
  device_std_pct: number;
  read_std_pct: number;
  chip_seed: number;
  read_seed: number;
  n_reads: number;
  chip_device_clipped_cells: number;
  reads: ParityRead[];
}

export interface ParityFixturesFile {
  description: string;
  tolerance: { probability_abs: number; logit_abs: number; margin_abs: number };
  normal_cdf_note: string;
  cases: ParityCase[];
}

export interface AppData {
  manifest: ManifestFile;
  modelsFile: ModelsFile;
  experiments: ExperimentsFile;
  gaugeImages: GaugeImagesFile;
  chipLab: ChipLabFile;
}
