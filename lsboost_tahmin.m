% %function [rmse_out, y_true_out, y_pred_out] = lsboost_tahmin()
% set(0, 'DefaultFigureVisible', 'off');

clear; clc; close all;

%% ---------- Veri Yükleme ----------
data = readmatrix('BantryBayMatlab');
data = data(:);
data(isnan(data)) = 0;

%% ---------- Lag Feature ----------
lag = 3;
X = [];
Y = [];

for i = lag+1:length(data)
    X = [X; data(i-lag:i-1)'];
    Y = [Y; data(i)];
end

%% ---------- Train / Test Split ----------
trainRatio = 0.7;
trainSize = round(trainRatio * size(X,1));

X_train = X(1:trainSize,:);
Y_train = Y(1:trainSize);
X_test  = X(trainSize+1:end,:);
Y_test  = Y(trainSize+1:end);

%% ---------- Normalizasyon ----------
y_min = min(Y_train);
y_max = max(Y_train);
rangeY = y_max - y_min + eps;

Y_train_n = (Y_train - y_min) / rangeY;
Y_test_n  = (Y_test  - y_min) / rangeY;

%% ---------- LSBOOST ----------
model = fitrensemble( ...
    X_train, Y_train_n, ...
    'Method', 'LSBoost', ...
    'NumLearningCycles', 300, ...
    'LearnRate', 0.05);

%% ---------- Tahmin ----------
Y_train_pred_n = predict(model, X_train);
Y_test_pred_n  = predict(model, X_test);

%% ---------- Denormalizasyon ----------
Y_train_pred = Y_train_pred_n * rangeY + y_min;
Y_test_pred  = Y_test_pred_n  * rangeY + y_min;

Y_train_real = Y_train;
Y_test_real  = Y_test;

%% ---------- Metrics ----------
calcMetrics = @(y,yp) struct( ...
    'MSE', mean((y-yp).^2), ...
    'RMSE', sqrt(mean((y-yp).^2)), ...
    'MAE', mean(abs(y-yp)), ...
    'MAPE', mean(abs((y-yp)./(y+eps))) * 100, ...
    'R2', 1 - sum((y-yp).^2)/sum((y-mean(y)).^2) );

trainM = calcMetrics(Y_train_real, Y_train_pred);
testM  = calcMetrics(Y_test_real, Y_test_pred);

%% ---------- METRİKLERİ LİSTELE (TEKİL ÇALIŞTIRMA İÇİN) ----------
fprintf('\n========== LSBOOST RESULTS ==========\n');
fprintf('TRAIN - MSE: %.4f, RMSE: %.4f, MAE: %.4f, R²: %.4f\n', ...
    trainM.MSE, trainM.RMSE, trainM.MAE, trainM.R2);
fprintf('TEST  - MSE: %.4f, RMSE: %.4f, MAE: %.4f, R²: %.4f\n', ...
    testM.MSE, testM.RMSE, testM.MAE, testM.R2);
fprintf('======================================\n\n');

%% ---------- Sonuç Tablosu ----------
Table_Results = table( ...
    categorical({'MSE';'RMSE';'MAE';'MAPE';'R2'}), ...
    [trainM.MSE; trainM.RMSE; trainM.MAE; trainM.MAPE; trainM.R2], ...
    [testM.MSE; testM.RMSE; testM.MAE; testM.MAPE; testM.R2], ...
    'VariableNames', {'Metric','Training','Test'});

disp(Table_Results);

%% ---------- Grafik ----------
figure;
subplot(2,1,1)
plot(Y_train_real,'b'); hold on;
plot(Y_train_pred,'r--');
legend('Real','Predicted');
title('Training Results');
grid on;

subplot(2,1,2)
plot(Y_test_real,'b'); hold on;
plot(Y_test_pred,'r--');
legend('Real','Predicted');
title('Test Results');
grid on;

% ===== STANDARD OUTPUT =====
rmse_out = testM.RMSE;
y_true_out = Y_test_real;
y_pred_out = Y_test_pred;

%% ===== TRAIN & TEST METRICS FOR VALIDATION =====
%% ----- TEST METRICS -----
test_mse_out = testM.MSE;
test_rmse_out = testM.RMSE;
test_mae_out = testM.MAE;
test_r2_out = testM.R2;
test_true_out = Y_test_real;
test_pred_out = Y_test_pred;

%% ----- TRAIN METRICS -----
train_mse_out = trainM.MSE;
train_rmse_out = trainM.RMSE;
train_mae_out = trainM.MAE;
train_r2_out = trainM.R2;
train_true_out = Y_train_real;
train_pred_out = Y_train_pred;

%end