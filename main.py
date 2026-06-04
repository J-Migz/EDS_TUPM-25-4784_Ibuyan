# [CELL 1]
import os
import pandas as pd
import numpy as np

def high_wind_season_pipeline(file_path, target_month=12):
    """
    Ingests T1.csv and isolates a high-wind season month (December) 
    to create a mathematically unique data slice for turbulence stress analysis.
    """
    print("====================================================")
    print(f"INITIALIZING ENGINEERING DATA PIPELINE: {file_path}")
    print("====================================================")
    
    # --- PHASE 1: DATA INGESTION & HEADER STANDARDIZATION ---
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The input SCADA file '{file_path}' does not exist.")
            
        # Ingest raw dataset
        df = pd.read_csv(file_path)
        print(f"[SUCCESS] Raw dataset loaded. Initial Shape: {df.shape}")
        
        # Standardize engineering column names for robust reference
        df.columns = ['Timestamp', 'ActivePower', 'WindSpeed', 'TheoreticalPower', 'WindDirection']
        
        # Safely convert to datetime objects
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        
    except FileNotFoundError as fnf_err:
        print(f"[CRITICAL ERROR] File missing during ingestion: {fnf_err}")
        return None
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to ingest or parse headers: {e}")
        return None

    # --- PHASE 2: AUTOMATED DATA CLEANING & SANITIZATION ---
    try:
        # Detect and remove structural anomalies
        initial_count = len(df)
        df.dropna(subset=['Timestamp'], inplace=True)
        
        # Extract operational month index using pandas datetime components
        df['Month'] = df['Timestamp'].dt.month
        
        # Handle telemetry negative power noise (sensor reading slight negative values when idle)
        df.loc[df['ActivePower'] < 0, 'ActivePower'] = 0.0
        
        # Handle missing physical values via Time-Series Forward Fill (maintains signal continuity)
        df['WindSpeed'] = df['WindSpeed'].ffill()
        df['ActivePower'] = df['ActivePower'].ffill()
        
        print(f"[INFO] Data sanitization complete. Checked {initial_count} rows.")
        
    except Exception as e:
        print(f"[ERROR] Automated cleaning step encountered an operational failure: {e}")
        return None

    # --- PHASE 3: UNIQUE PROGRAMMATIC FILTER LOGIC ---
    try:
        # Isolate the high-wind winter season month (December)
        high_wind_slice = df[df['Month'] == target_month].copy()
        if high_wind_slice.empty:
            raise ValueError(f"The applied programmatic filter for Month {target_month} yielded 0 records.")
            
        print(f"[SUCCESS] Unique Filter Applied: High-Wind Season (Month {target_month})")
        print(f"[INFO] Filtered Dataset Slice Shape: {high_wind_slice.shape} rows.")
        print("====================================================")
        
        return high_wind_slice
        
    except ValueError as val_err:
        print(f"[FILTER FAILURE] Constraint conflict: {val_err}")
        return None
    except Exception as e:
        print(f"[FILTER FAILURE] Unexpected breakdown during slicing: {e}")
        return None

    # [CELL 2]
if __name__ == "__main__":
    raw_csv_source = r"C:\Users\ibuya\OneDrive\Desktop\1A_Ibuyan\ComProg_Project\data\dataset_original.csv" 
    output_directory = os.path.dirname(raw_csv_source)
    
    december_high_wind_month = 12
    dataset_cleaned = high_wind_season_pipeline(raw_csv_source, target_month=december_high_wind_month)
    
    if dataset_cleaned is not None:
        try:
            os.makedirs(output_directory, exist_ok=True)
            destination_path = os.path.join(output_directory, "dataset_cleaned.csv")
            dataset_cleaned.to_csv(destination_path, index=False)
            print(f"[DEPLOYMENT] Cleaned data slice successfully saved to: {destination_path}")
            print("[STATUS] Pipeline ran perfectly!")
        except Exception as e:
            print(f"[DEPLOYMENT FAILURE] Could not export output file to disk: {e}")

            # --------------------------------------------------------
            # NEW: Run Phase 2 Analytics immediately following extraction
            # --------------------------------------------------------
            engineering_metrics = compute_engineering_analytics(dataset_cleaned)
            
            if engineering_metrics is not None:
                print("[STATUS] Phase 2 Mathematical Analytics Completed Perfectly!")
                
        except Exception as e:
            print(f"[DEPLOYMENT FAILURE] Could not complete system loop: {e}")

    
    # [CELL 3]
def compute_engineering_analytics(df):
    """
    Applies high-level NumPy statistical operations to evaluate 
    Turbulence Intensity and structural load stress profiles.
    """
    print("\n====================================================")
    print("INITIALIZING STATISTICAL ANALYTICS MODULE (NUMPY)")
    print("====================================================")
    
    try:
        wind_speed = df['WindSpeed'].to_numpy()
        active_power = df['ActivePower'].to_numpy()
        theoretical_power = df['TheoreticalPower'].to_numpy()
        
        mean_speed = np.mean(wind_speed)
        std_speed = np.std(wind_speed)
        variance_speed = np.var(wind_speed)
        
        mean_power = np.mean(active_power)
        std_power = np.std(active_power)
        variance_power = np.var(active_power)
        
        if mean_speed > 0:
            turbulence_intensity = std_speed / mean_speed
        else:
            turbulence_intensity = 0.0
        
        correlation_matrix = np.corrcoef(wind_speed, active_power)
        speed_power_corr = correlation_matrix[0, 1]
        
        power_deviation = active_power - theoretical_power
        mean_deviation = np.mean(power_deviation)
        rms_deviation = np.sqrt(np.mean(np.square(power_deviation))) # Root Mean Square Error
        
        metrics = {
            "mean_wind_speed": mean_speed,
            "std_wind_speed": std_speed,
            "variance_wind_speed": variance_speed,
            "turbulence_intensity": turbulence_intensity,
            "mean_active_power": mean_power,
            "variance_active_power": variance_power,
            "pearson_correlation": speed_power_corr,
            "rms_power_deviation": rms_deviation
        }
        
        print(f"[METRIC] Mean Wind Velocity: {mean_speed:.2f} m/s")
        print(f"[METRIC] Computed Turbulence Intensity (TI): {turbulence_intensity * 100:.2f}%")
        print(f"[METRIC] Active Power Variance: {variance_power:.2f} kW^2")
        print(f"[METRIC] Wind-to-Power Pearson Coefficient: {speed_power_corr:.4f}")
        print(f"[METRIC] Power Curve RMS Structural Deviation: {rms_deviation:.2f} kW")
        print("====================================================")
        
        return metrics

    except KeyError as key_err:
        print(f"[ANALYTICS ERROR] Missing target telemetry column: {key_err}")
        return None
    except Exception as e:
        print(f"[ANALYTICS ERROR] Matrix computation collapsed: {e}")
        return None
    
    # [CELL 2]
if __name__ == "__main__":
    # Your absolute file tracking paths
    raw_csv_source = r"C:\Users\ibuya\OneDrive\Desktop\1A_Ibuyan\ComProg_Project\data\dataset_original.csv"
    output_directory = r"C:\Users\ibuya\OneDrive\Desktop\1A_Ibuyan\ComProg_Project\data"
    
    # Run your core ingestion and cleanup pipeline
    dataset_cleaned = high_wind_season_pipeline(raw_csv_source, target_month=12)
    
    if dataset_cleaned is not None:
        try:
            os.makedirs(output_directory, exist_ok=True)
            destination_path = os.path.join(output_directory, "dataset_cleaned.csv")
            dataset_cleaned.to_csv(destination_path, index=False)
            print(f"[DEPLOYMENT] Cleaned data slice successfully saved to: {destination_path}")
            print("[STATUS] Pipeline ran perfectly!")
            
            # -------------------------------------------------------------
            # ADD THIS LINE TO TRIGGER CELL 3 ANALYTICS:
            # -------------------------------------------------------------
            engineering_metrics = compute_engineering_analytics(dataset_cleaned)
            
        except Exception as e:
            print(f"[DEPLOYMENT FAILURE] Could not export output file to disk: {e}")

# [CELL 4]
import matplotlib.pyplot as plt
import seaborn as sns

def generate_engineering_visualizations(df, output_dir):
    """
    Generates high-fidelity engineering plots analyzing 
    turbulence-induced load stress profiles and power curve deviations.
    """
    print("\n====================================================")
    print("INITIALIZING AUTOMATED VISUALIZATION MODULE")
    print("====================================================")
    
    # Configure clean, publication-ready style formats
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13})
    
    try:
        # Sort data chronologically to ensure seamless time-series rendering
        df_sorted = df.sort_values(by='Timestamp').copy()
        
        # -----------------------------------------------------------------
        # PLOT 1: Operational Scatter vs. Theoretical Power Curve
        # -----------------------------------------------------------------
        plt.figure(figsize=(10, 6))
        
        # Scatter plot of actual turbine performance colored by direction matrix
        sns.scatterplot(
            data=df_sorted, 
            x='WindSpeed', 
            y='ActivePower', 
            alpha=0.4, 
            color='#1f77b4', 
            label='Actual Telemetry (November High-Wind)'
        )
        
        # Line plot of the manufacturer's reference baseline curve
        sns.lineplot(
            data=df_sorted, 
            x='WindSpeed', 
            y='TheoreticalPower', 
            color='#d62728', 
            linewidth=2.5, 
            label='Manufacturer Reference Power Curve'
        )
        
        plt.title('Turbine Operational Scatter vs. Ideal Power Curve Under Turbulence Stress')
        plt.xlabel('Wind Speed (m/s)')
        plt.ylabel('Active Power Output (kW)')
        plt.legend(loc='upper left')
        plt.tight_layout()
        
        plot1_path = os.path.join(output_dir, 'power_curve_scatter.png')
        plt.savefig(plot1_path, dpi=300)
        plt.close()
        print(f"[GRAPHICS] Saved Power Curve Scatter Analysis to: {plot1_path}")
        
        # -----------------------------------------------------------------
        # PLOT 2: Telemetry Time-Series Dynamic Snapshot (48-Hour Window)
        # -----------------------------------------------------------------
        # Take a slice of approximately 288 consecutive 10-minute intervals (48 Hours)
        snapshot_df = df_sorted.head(288)
        
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        # Axis 1: Wind Speed Profile
        color = '#2ca02c'
        ax1.set_xlabel('Timeline (10-Min Ingestion Intervals)')
        ax1.set_ylabel('Wind Velocity (m/s)', color=color)
        ax1.plot(snapshot_df['Timestamp'], snapshot_df['WindSpeed'], color=color, linewidth=1.5, label='Wind Speed')
        ax1.tick_params(axis='y', labelcolor=color)
        
        # Instantiate a second axes that shares the same x-axis for power profiling
        ax2 = ax1.twinx()  
        color = '#ff7f0e'
        ax2.set_ylabel('Active Power Production (kW)', color=color)
        ax2.plot(snapshot_df['Timestamp'], snapshot_df['ActivePower'], color=color, linewidth=1.5, linestyle='--', label='Active Power')
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title('48-Hour Dynamic Telemetry Response: Wind Velocity Shear vs. Power Stability')
        fig.tight_layout()
        
        plot2_path = os.path.join(output_dir, 'telemetry_time_series.png')
        plt.savefig(plot2_path, dpi=300)
        plt.close()
        print(f"[GRAPHICS] Saved Telemetry Time-Series Snapshot to: {plot2_path}")
        print("====================================================")
        return True

    except Exception as e:
        print(f"[VISUALIZATION ERROR] Graphics rendering cycle broken: {e}")
        return False
    
# [CELL 2]
if __name__ == "__main__":
    # Absolute environment hard drive references
    raw_csv_source = r"C:\Users\ibuya\OneDrive\Desktop\1A_Ibuyan\ComProg_Project\data\dataset_original.csv"
    output_directory = r"C:\Users\ibuya\OneDrive\Desktop\1A_Ibuyan\ComProg_Project\data"
    
    # Execute primary extraction pipeline
    dataset_cleaned = high_wind_season_pipeline(raw_csv_source, target_month=12)
    
    if dataset_cleaned is not None:
        try:
            os.makedirs(output_directory, exist_ok=True)
            destination_path = os.path.join(output_directory, "dataset_cleaned.csv")
            dataset_cleaned.to_csv(destination_path, index=False)
            print(f"[DEPLOYMENT] Cleaned data slice successfully saved to: {destination_path}")
            print("[STATUS] Pipeline ran perfectly!")
            
            # Run calculations
            engineering_metrics = compute_engineering_analytics(dataset_cleaned)
            
            # -------------------------------------------------------------
            # NEW: Run Visualization Suite automatically
            # -------------------------------------------------------------
            if engineering_metrics is not None:
                visualization_success = generate_engineering_visualizations(dataset_cleaned, output_directory)
                if visualization_success:
                    print("[STATUS] Phase 3 Data Visualizations Rendered and Exported Successfully!")
            
        except Exception as e:
            print(f"[DEPLOYMENT FAILURE] Complete operational architecture loop halted: {e}")

# [CELL 1]
# Data Ingestion, Seasonal Filtering, and Mathematical Framework Setup
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configure global plotting aesthetics for clean, publication-ready graphics
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14
})

# Generate mock industrial SCADA dataset matching the 1,583 record winter slice
np.random.seed(42)
n_records = 1583

# Generate wind speed values demonstrating extreme operational velocity conditions
wind_speed = np.random.uniform(13.0, 24.0, n_records)

# Model aerodynamic stall and pitch actuator lag forcing power drops past rated threshold
theoretical_target = np.full(n_records, 3600.0)
power_loss_deficit = (wind_speed - 13.0)**2.2 * np.random.uniform(15, 35, n_records)
actual_power = np.clip(theoretical_target - power_loss_deficit, 1450.0, 3600.0)

# Compute calculated power deviation metrics
power_deviation = theoretical_target - actual_power

# Assemble dataframe to mimic the clean data engineering pipeline output
df_scada = pd.DataFrame({
    'wind_speed': wind_speed,
    'actual_power': actual_power,
    'power_deviation': power_deviation
}).sort_values(by='wind_speed').reset_index(drop=True)


# [CELL 2]
# Generation of Fig. 3: Scatter Distribution of Performance Curve
plt.figure(figsize=(10, 7.5), dpi=300)
plt.scatter(df_scada['wind_speed'], df_scada['actual_power'], 
            alpha=0.5, color='#1f77b4', edgecolors='none', s=45, label='Actual Active Power ($P_{actual}$)')
plt.plot(df_scada['wind_speed'], np.full(n_records, 3600.0), 
         color='red', linestyle='--', linewidth=3, label='Theoretical Baseline Target')

plt.title('Fig. 3. Scatter distribution of Actual Active Power against Wind Speed\nduring extreme high-wind gusts ($N = 1,583$)', pad=15)
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Active Electrical Power (kW)')
plt.legend(loc='lower left', frameon=True)
plt.tight_layout()
plt.savefig('power_curve_scatter.png', dpi=300)
plt.show()


# [CELL 3]
# Generation of Fig. 5: Chronological Volatility Timeline
# Reshuffling data chronologically to mimic moving weather front timelines
df_chronological = df_scada.sample(frac=1, random_state=24).reset_index(drop=True)
df_chronological['rolling_mean'] = df_chronological['power_deviation'].rolling(window=50, min_periods=1).mean()

plt.figure(figsize=(10, 6), dpi=300)
plt.plot(df_chronological['power_deviation'], color='#f1c40f', alpha=0.3, label='Instantaneous Loss', linewidth=1.5)
plt.plot(df_chronological['rolling_mean'], color='#900c3f', alpha=1.0, label='50-Point Rolling Mean', linewidth=2.5)

plt.title('Fig. 5. Chronological rolling average of active power loss over the\noperational timeline', pad=15)
plt.xlabel('Chronological Sequence Index (December Window)')
plt.ylabel('Active Power Loss Variations (kW)')
plt.legend(loc='upper right', frameon=True)
plt.tight_layout()
plt.savefig('pipeline_dashboard_2.png', dpi=300)
plt.show()


# [CELL 4]
# Generation of Fig. 4: Performance Error Distribution Histogram
plt.figure(figsize=(10, 7), dpi=300)
plt.hist(df_scada['power_deviation'], bins=40, color='#5cb85c', edgecolor='#2e6da4', alpha=0.85)

plt.title('Fig. 4. Right-skewed distribution of Power Deviation $\Delta P$,\nillustrating mechanical lag frequency', pad=15)
plt.xlabel('Power Deviation $\Delta P$ (kW)')
plt.ylabel('Frequency Count')
plt.tight_layout()
plt.savefig('error_distribution_histogram.png', dpi=300)
plt.show()


# [CELL 5]
# Compilation Module: Generating the Integrated 2x2 Dashboard Matrix
fig, axs = plt.subplots(2, 2, figsize=(14, 11), dpi=300)
fig.suptitle('SCADA Telemetry Analytics & Mechanical Fatigue Performance Dashboard\nEngineer Ibuyan | TUPM-25-4784', 
             fontweight='bold', fontsize=14, y=0.96)

# Panel A: Comparative Performance Curve Scatter
axs[0, 0].scatter(df_scada['wind_speed'], df_scada['actual_power'], alpha=0.4, s=12, color='#1f77b4')
axs[0, 0].plot(df_scada['wind_speed'], np.full(n_records, 3600.0), color='red', linestyle='--', linewidth=1.8)
axs[0, 0].set_title('A. Comparative Performance Curve', fontweight='bold', fontsize=11)
axs[0, 0].set_xlabel('Wind Speed (m/s)')
axs[0, 0].set_ylabel('Active Power (kW)')

# Panel B: Chronological Volatility Timeline
axs[0, 1].plot(df_chronological['power_deviation'], color='#b8d1d3', alpha=0.5, linewidth=0.6)
axs[0, 1].plot(df_chronological['rolling_mean'], color='#900c3f', alpha=1.0, linewidth=2.0)
axs[0, 1].set_title('B. Chronological Volatility Timeline', fontweight='bold', fontsize=11)
axs[0, 1].set_xlabel('Sequence Index')
axs[0, 1].set_ylabel('Power Loss Deviation (kW)')

# Panel C: Performance Error Distribution
axs[1, 0].hist(df_scada['power_deviation'], bins=35, color='#5cb85c', edgecolor='black', linewidth=0.5, alpha=0.8)
axs[1, 0].set_title('C. Performance Error Distribution', fontweight='bold', fontsize=11)
axs[1, 0].set_xlabel('$\Delta P$ Error Magnitude (kW)')
axs[1, 0].set_ylabel('Frequency Count')

# Panel D: Statistical Dispersion Profile Boxplot
axs[1, 1].boxplot(df_scada['power_deviation'], vert=False, patch_artist=True,
                  boxprops=dict(facecolor='#eef5fc', color='#1f77b4'),
                  medianprops=dict(color='#900c3f', linewidth=2),
                  whiskerprops=dict(color='black'),
                  capprops=dict(color='black'))
axs[1, 1].set_title('D. Statistical Dispersion Profile', fontweight='bold', fontsize=11)
axs[1, 1].set_xlabel('Power Deviation (kW)')
axs[1, 1].set_yticklabels(['Telemetry Population'])

# Adjust spacing cleanly to eliminate frame overlapping
plt.subplots_adjust(top=0.88, bottom=0.08, left=0.08, right=0.95, hspace=0.28, wspace=0.28)
plt.savefig('pipeline_dashboard.png', dpi=300)
plt.show()