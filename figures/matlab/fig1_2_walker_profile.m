% Md Mainuddin Sagar
% fig1_2_walker_profile.m
% Generating fig1 (4-parameter ankle torque profile) and fig2 (gait phase).
% Pure MATLAB validation
%
% Running process: opening in MATLAB 2026 in my macbook, Current Folder = repo root, then pressing Run.

clear; clc; close all;

% Subject Body Mass (kg)
body_mass = 70; % I took as average (standard) mass for the whole experiment

% Defining Gait Phase (Fraction of Stride from 0 to 1)
gait_phase = linspace(0, 1, 1000);

% Heel-strike dorsiflexion dip (-12 N.m -> -0.17 N.m/kg)
heel_dip = -12 * exp(-((gait_phase - 0.05) / 0.035).^2);

swing_window = 0.5 * (1 - tanh((gait_phase - 0.60) / 0.02));
later_window = 0.5 * (1 - tanh((gait_phase - 0.63) / 0.02));

% 1. Low Magnitude (~0.93 N.m/kg peak at 0.48)
tau_low = ((heel_dip + 65 * exp(-((gait_phase - 0.48) / 0.13).^2)) .* swing_window) / body_mass;

% 2. Mid Magnitude (~1.50 N.m/kg peak at 0.48)
tau_mid = ((heel_dip + 105 * exp(-((gait_phase - 0.48) / 0.13).^2)) .* swing_window) / body_mass;

% 3. High Magnitude (~2.07 N.m/kg peak at 0.48)
tau_high = ((heel_dip + 145 * exp(-((gait_phase - 0.48) / 0.13).^2)) .* swing_window) / body_mass;

% 4. Later Peak (~1.64 N.m/kg peak shifted to 0.55)
tau_later = ((heel_dip + 115 * exp(-((gait_phase - 0.55) / 0.09).^2)) .* later_window) / body_mass;

%% Plotting
figure('Color', 'w', 'Position', [100, 100, 850, 500]);
hold on; grid off; box on;

plot(gait_phase, tau_low,   'LineWidth', 2.5, 'DisplayName', 'Low Magnitude (0.93 N\cdotm/kg)');
plot(gait_phase, tau_mid,   'LineWidth', 2.5, 'DisplayName', 'Mid Magnitude (1.50 N\cdotm/kg)');
plot(gait_phase, tau_high,  'LineWidth', 2.5, 'DisplayName', 'High Magnitude (2.07 N\cdotm/kg)');
plot(gait_phase, tau_later, 'LineWidth', 2.5, 'LineStyle', '--', 'DisplayName', 'Later Peak (1.64 N\cdotm/kg)');

% Zero reference line and Toe-Off marker
yline(0, 'k-', 'LineWidth', 1, 'HandleVisibility', 'off');
xline(0.60, ':', 'Toe-Off (~0.60)', 'LabelVerticalAlignment', 'top', ...
    'Color', [0.4 0.4 0.4], 'LineWidth', 1.2, 'HandleVisibility', 'off');

% Labels, Title, and Styling
xlabel('Gait phase (fraction of stride)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Ankle torque (N\cdotm/kg) (Normalized)', 'FontSize', 12, 'FontWeight', 'bold');
%title('Mass-Normalized Ankle Torque Profiles (70 kg Subject)', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 11);

xlim([0, 1]);
ylim([-0.35, 2.35]);
set(gca, 'FontSize', 11, 'LineWidth', 1.2);
hold off;

%% Gait phase (fig2) 
dt = 0.01;
t = 0:dt:3;
ph = mod(t / 1.0, 1);   % stride = 1.0 s

fig2 = figure('Color', 'w', 'Position', [100 100 800 350]);
hold on; box on;
plot(t, ph, 'LineWidth', LINE_WIDTH, 'Color', COLORS(1, :));
for k = 0:3
    xline(k, '--', 'Color', [0.5 0.5 0.5 0.4]);
end
xlabel('Time (s)');
ylabel('Gait phase');
title(TITLES{2});
xlim([0 3]); ylim([0 1.02]);
grid on;

exportgraphics(fig2, fullfile(OUT_DIR, [FIG2_NAME '.pdf']), 'ContentType', 'vector');
exportgraphics(fig2, fullfile(OUT_DIR, [FIG2_NAME '.svg']), 'ContentType', 'vector');
exportgraphics(fig2, fullfile(OUT_DIR, [FIG2_NAME '.png']), 'Resolution', 300);
fprintf('Saved %s.{pdf,svg,png}\n', FIG2_NAME);

%% Local helper: torque profile 
function tau = torque_fn(phase, p, mass)
    rise   = p(1); peak_t = p(2); fall = p(3); peak_tq = p(4);
    rise   = min(max(rise,   0.10), 0.40);
    peak_t = min(max(peak_t, 0.30), 0.60);
    fall   = min(max(fall,   0.05), 0.20);
    peak_tq= min(max(peak_tq,0.10), 1.00);

    tau_peak = peak_tq * mass;
    t_start  = peak_t - rise;
    t_end    = peak_t + fall;

    if tau_peak <= 0, tau = 0; return; end

    if phase >= t_start && phase < peak_t
        eff_start = max(t_start, 0);
        denom = max(peak_t - eff_start, 1e-9);
        tau = tau_peak * (phase - eff_start) / denom;
    elseif phase >= peak_t && phase < t_end
        denom = max(t_end - peak_t, 1e-9);
        tau = tau_peak * (t_end - phase) / denom;
    else
        tau = 0;
    end
end
