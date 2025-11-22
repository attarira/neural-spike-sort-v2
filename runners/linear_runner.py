import argparse
import json
from pathlib import Path
import sys
import logging
from typing import Optional, Tuple
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from spike_sort import ExperimentRunner
from spike_sort import ResultsAnalyzer
import spikeinterface.full as si
from spike_sort.utils.runner_helpers import (
    setup_logging,
    print_header,
    create_synthetic_recording,
    load_real_recording,
    slice_recording,
    print_recording_info,
    prepare_spike_features,
    match_ground_truth,
    align_true_k,
    print_spike_feature_info,
    analyze_and_print,
    save_metadata,
    visualize_best_clusters,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the linear runner."""
    p = argparse.ArgumentParser(
        description="Run spike sorting experiments with linear dimensionality reduction methods",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Recording configuration
    recording_group = p.add_argument_group("Recording Configuration")
    recording_group.add_argument(
        "--mode", 
        type=str, 
        choices=["synthetic", "real"], 
        default="synthetic",
        help="Data source: synthetic (with ground truth) or real (no ground truth)"
    )
    recording_group.add_argument(
        "--num-units", 
        type=int, 
        default=200,
        help="Number of units for synthetic recordings"
    )
    recording_group.add_argument(
        "--recording-duration",
        type=float,
        default=300.0,
        help="Total duration of synthetic recording in seconds (default: 300s = 5 minutes)"
    )
    recording_group.add_argument(
        "--subset-duration", 
        type=float, 
        default=10.0,
        help="Duration to analyze in seconds (None = use full recording)"
    )
    recording_group.add_argument(
        "--recording-folder", 
        type=str, 
        default=None,
        help="Path to saved recording extractor (required for real mode)"
    )
    
    # Spike detection
    detection_group = p.add_argument_group("Spike Detection")
    detection_group.add_argument(
        "--threshold", 
        type=float, 
        default=5.0,
        help="Detection threshold in MAD (median absolute deviation) units"
    )
    
    # Configuration files
    config_group = p.add_argument_group("Configuration Files")
    config_group.add_argument(
        "--dim-config", 
        type=str, 
        default="configs/dimensionality_reduction/linear.yaml",
        help="Path to dimensionality reduction configuration YAML"
    )
    config_group.add_argument(
        "--clust-config", 
        type=str, 
        default="configs/clustering/common.yaml",
        help="Path to clustering configuration YAML"
    )
    
    # Output configuration
    output_group = p.add_argument_group("Output Configuration")
    output_group.add_argument(
        "--output-dir", 
        type=str, 
        default="./results",
        help="Directory to save results"
    )
    output_group.add_argument(
        "--intermediate-save-every", 
        type=int, 
        default=100,
        help="Save intermediate results every N experiments (0 = disable)"
    )
    
    # Parallelization
    parallel_group = p.add_argument_group("Parallelization")
    parallel_group.add_argument(
        "--n-jobs", 
        type=int, 
        default=-1,
        help="Number of parallel jobs (-1 = all CPUs)"
    )
    parallel_group.add_argument(
        "--parallel-strategy", 
        type=str, 
        choices=["threads", "processes"], 
        default="threads",
        help="Parallelization backend"
    )
    parallel_group.add_argument(
        "--max-workers", 
        type=int, 
        default=None,
        help="Maximum number of parallel workers (None = use n_jobs)"
    )
    parallel_group.add_argument(
        "--batch-size", 
        type=int, 
        default=1,
        help="Number of experiments per batch"
    )
    parallel_group.add_argument(
        "--pre-dispatch", 
        type=str, 
        default=None,
        help="Number of jobs to pre-dispatch (e.g., '2*n_jobs')"
    )
    
    # Preprocessing pipeline controls
    preprocess_group = p.add_argument_group("Preprocessing Pipeline")
    preprocess_group.add_argument(
        "--apply-ibl", 
        action="store_true",
        help="Apply IBL preprocessing pipeline (highpass, phase shift, bad channel detection, etc.)"
    )
    preprocess_group.add_argument(
        "--correct-motion", 
        action="store_true",
        help="Apply motion correction (requires --apply-ibl)"
    )
    preprocess_group.add_argument(
        "--cache-dir", 
        type=str, 
        default=None,
        help="Directory to cache preprocessing results"
    )
    preprocess_group.add_argument(
        "--save-motion", 
        action="store_true",
        help="Save motion correction data to disk"
    )
    preprocess_group.add_argument(
        "--save-rec", 
        action="store_true",
        help="Save preprocessed recording to disk"
    )
    
    # Visualization and export
    viz_group = p.add_argument_group("Visualization and Export")
    viz_group.add_argument(
        "--plot-3d",
        action="store_true",
        help="Create 3D matplotlib visualization"
    )
    viz_group.add_argument(
        "--skip-matplotlib", 
        action="store_true",
        help="Skip matplotlib visualizations (only useful with --export-to-phy)"
    )
    
    # Debugging
    debug_group = p.add_argument_group("Debugging")
    debug_group.add_argument(
        "--debug", 
        action="store_true",
        help="Enable debug logging"
    )
    
    return p.parse_args()


def main():
    """Entrypoint for running the linear pipeline on synthetic or real data."""
    
    # Initialization: Parse Arguments + Setup Logging
    # ==========================================================================================
    # Parse arguments and initialize logging for visibility
    args = parse_args()
    setup_logging(args.debug)
    print_header("Linear Dimensionality Reduction + Clustering Pipeline") 
    
    # Log configuration
    logging.info(f"Mode: {args.mode}")
    logging.info(f"Output directory: {args.output_dir}")
    # ==========================================================================================

    if args.mode == "synthetic":
        # Step 1: Create Synthetic Recording
        # ==========================================================================================
        # Create a synthetic recording based on Neuropixels1-384 probe (384 channels @ 30kHz)
        # with specified recording length in seconds.
        # Comes with static and drift versions along with ground truth (actual # units)
        print(f"\n[Recording] Generating synthetic data...")
        print(f"  Units: {args.num_units}")
        print(f"  Duration: {args.recording_duration}s")
        
        static_rec, drift_rec, gt_sorting = create_synthetic_recording(
            num_units=args.num_units,
            duration=args.recording_duration
        )
        # ==========================================================================================
        
        
        # Step 2: Slice Synthetic Recording to Desired Range
        # ==========================================================================================
        # Slice dataset to subset duration for faster iteration when desired
        if args.subset_duration is not None and args.subset_duration < args.recording_duration:
            print(f"\n[Recording] Slicing to {args.subset_duration}s for analysis...")
            recording, gt_sorting = slice_recording(
                recording=static_rec,
                duration_s=args.subset_duration,
                gt_sorting=gt_sorting
            )
        else:
            print(f"\n[Recording] Using full {args.recording_duration}s recording...")
            recording = static_rec
            args.subset_duration = args.recording_duration
        
        # Some statistics
        print_recording_info(recording, args.subset_duration)
        print(f"  Ground truth units: {gt_sorting.get_num_units()}")
        # ==========================================================================================
        
        # Step 3: Preprocess Recording to Obtain: Feature Matrix, Peak Locations, Metadata
        # ==========================================================================================
        # Preprocess recording to obtain:
        # - Feature matrix (each row is one detected spike)
        # - Peak locations (sample_index, channel_index for each spike)
        # - Metadata (spike count, feature count, etc.)
        print(f"\n[Preprocessing] Starting pipeline...")
        print(f"  Detection threshold: {args.threshold} MAD")
        print(f"  IBL pipeline: {'ON' if args.apply_ibl else 'OFF'}")
        print(f"  Motion correction: {'ON' if args.correct_motion else 'OFF'}")
        
        X, peak_locations, meta = prepare_spike_features(
            recording,
            args.threshold,
            apply_ibl_pipeline=args.apply_ibl,
            synthetic_pipeline=True,
            correct_motion=args.correct_motion,
            cache_dir=args.cache_dir,
            save_motion=args.save_motion,
            save_rec=args.save_rec,
            job_kwargs=dict(
                n_jobs=args.n_jobs, 
                pool_engine="process", 
                chunk_duration="1s", 
                progress_bar=True
            )
        )
        
        # For each spike, check if it matches (approximately) to a ground truth spike
        print(f"\n[Ground Truth] Matching detected spikes to ground truth...")
        y = match_ground_truth(
            gt_sorting=gt_sorting,
            peak_locations=peak_locations,
            recording=recording
        )
        
        # Count matched spikes
        n_matched = np.sum(y != -1)
        match_rate = 100.0 * n_matched / len(y) if len(y) > 0 else 0.0
        print(f"  Matched: {n_matched}/{len(y)} spikes ({match_rate:.1f}%)")
        
        # Derive dataset name including unit count for traceability
        dataset_name = f"synthetic_linear_{gt_sorting.get_num_units()}units"
        
        # Store ground truth for later use
        true_k = gt_sorting.get_num_units()
        # ==========================================================================================    
    else:
        # Real mode: requires path to a saved extractor; no ground truth available
        if args.recording_folder is None:
            raise ValueError("--recording-folder is required for real mode")
        
        # Step 1: Load Real Recording
        # ==========================================================================================
        print(f"\n[Recording] Loading real recording from {args.recording_folder}...")
        recording = load_real_recording(recording_folder=args.recording_folder)
        # ==========================================================================================
        
        # Step 2: Slice Recording to Desired Range
        # ==========================================================================================
        if args.subset_duration is not None:
            print(f"\n[Recording] Slicing to {args.subset_duration}s for analysis...")
            recording, _ = slice_recording(
                recording=recording,
                duration_s=args.subset_duration,
                gt_sorting=None  # No ground truth for real data
            )
        else:
            total_duration = recording.get_num_frames() / recording.get_sampling_frequency()
            print(f"\n[Recording] Using full {total_duration:.1f}s recording...")
            args.subset_duration = total_duration
        
        # Some statistics
        print_recording_info(recording, args.subset_duration)
        # ==========================================================================================
        
        # Step 3: Preprocess Recording to Obtain: Feature Matrix, Peak Locations, Metadata
        # ==========================================================================================
        # Preprocess recording to obtain:
        # - Feature matrix (each row is one detected spike)
        # - Peak locations (sample_index, channel_index for each spike)
        # - Metadata (spike count, feature count, etc.)
        print(f"\n[Preprocessing] Starting pipeline...")
        print(f"  Detection threshold: {args.threshold} MAD")
        print(f"  IBL pipeline: {'ON' if args.apply_ibl else 'OFF'}")
        print(f"  Motion correction: {'ON' if args.correct_motion else 'OFF'}")
        
        X, peak_locations, meta = prepare_spike_features(
            recording,
            args.threshold,
            apply_ibl_pipeline=args.apply_ibl,
            synthetic_pipeline=False,
            correct_motion=args.correct_motion,
            cache_dir=args.cache_dir,
            save_motion=args.save_motion,
            save_rec=args.save_rec,
            job_kwargs=dict(
                n_jobs=args.n_jobs, 
                pool_engine="process", 
                chunk_duration="1s", 
                progress_bar=True
            )
        )
        
        # No ground truth available for real recordings
        y = None
        true_k = None
        
        dataset_name = "real_linear"
        # ==========================================================================================
  
    # Step A: Prepare Feature Matrix (Numerical Stability)
    # ==========================================================================================
    # Inspect feature matrix and cast to float64 for numerical stability
    print_spike_feature_info(X)
    
    if X.shape[0] == 0:
        logging.error("No spikes detected! Try lowering --threshold or checking your recording.")
        sys.exit(1)
    
    X = X.astype(np.float64, copy=False)
    # ==========================================================================================

    # Step B: Initialize Runner and Configs
    # ==========================================================================================
    # Initialize ExperimentRunner and load/merge configs
    print(f"\n[Experiment] Initializing runner...")
    print(f"  Parallelization: {args.parallel_strategy}")
    print(f"  Workers: {args.max_workers if args.max_workers else 'auto'}")
    print(f"  Batch size: {args.batch_size}")
    
    runner = ExperimentRunner(
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        verbose=True,
        silent_errors=True,
        intermediate_save_every=args.intermediate_save_every,
        parallel_strategy=args.parallel_strategy,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        pre_dispatch=args.pre_dispatch
    )
    
    print(f"\n[Experiment] Loading configurations...")
    print(f"  Dim. reduction: {args.dim_config}")
    print(f"  Clustering: {args.clust_config}")
    
    config = runner.load_and_merge(args.dim_config, args.clust_config)
    # ==========================================================================================

    # Step C: Align Fixed-k Clusterers to Ground Truth (Synthetic Data Only)
    # ==========================================================================================
    # Align fixed-k clusterers to synthetic ground truth (if available)
    if true_k is not None:
        print(f"\n[Experiment] Aligning fixed-k clusterers to ground truth k={true_k}")
        config = align_true_k(config, true_k)
    # ==========================================================================================

    # Step D: Execute Experiments
    # ==========================================================================================
    # Execute configured experiments and persist outputs
    print(f"\n[Experiment] Running grid search...")
    results = runner.run_experiments(
        X=X,
        config=config,
        y=y,
        dataset_name=dataset_name
    )
    
    print(f"\n[Experiment] Saving results...")
    runner.save_results()
    # ==========================================================================================

    # Step E: Save Metadata
    # ==========================================================================================
    # Save metadata for reproducibility
    print(f"\n[Metadata] Saving run information...")
    save_metadata(
        output_dir=Path(args.output_dir),
        recording=recording,
        meta=meta,
        mode=args.mode,
        duration=args.subset_duration,
        filename="linear_runner_metadata.json"
    )
    # ==========================================================================================

    # Step F: Analysis and Visualization
    # ==========================================================================================
    # Analyze results and create visualizations
    analyze_and_print(results)
    
    # Create matplotlib visualizations and/or export to Phy
    if not args.skip_matplotlib:
        print(f"\n[Visualization] Generating outputs...")
        
        viz_result = visualize_best_clusters(
            X=X,
            y=y,
            results=results,
            output_dir=Path(args.output_dir),
            plot_3d=args.plot_3d,
        )
    # ==========================================================================================
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == "__main__":
    main()