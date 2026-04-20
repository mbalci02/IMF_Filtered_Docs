% %function [rmse_out, y_true_out, y_pred_out] = gru_tahmin_modeli()
% set(0, 'DefaultFigureVisible', 'off');
clear; clc; close all;

%% ================== VERİ ==================
data = xlsread('BantryBayMatlab');
data = data(:);

data(isnan(data)) = 0;

%% ================== NORMALİZASYON ==================
data_min = min(data);
data_max = max(data);
data_norm = (data - data_min) / (data_max - data_min + eps);

%% ================== TRAIN - TEST ==================
N = length(data_norm);
trainSize = round(0.7 * N);

trainData = data_norm(1:trainSize);
testData  = data_norm(trainSize+1:end);

%% ================== SEQUENCE (LAG = 3) ==================
lag = 3;

nTrain = length(trainData) - lag;
XTrain = cell(nTrain,1);
YTrain = zeros(nTrain,1);

for i = 1:nTrain
    XTrain{i} = trainData(i:i+lag-1)';
    YTrain(i) = trainData(i+lag);
end

nTest = length(testData) - lag;
XTest = cell(nTest,1);
YTest = zeros(nTest,1);

for i = 1:nTest
    XTest{i} = testData(i:i+lag-1)';
    YTest(i) = testData(i+lag);
end

%% ================== GRU PARAMETRELER ==================
opt.NumOfHiddenLayers = 2;
opt.NumOfUnits = [100 100];   % LSTM ile birebir

%% ================== LAYER OLUŞTURMA ==================
layers = [sequenceInputLayer(1)];

for i = 1:opt.NumOfHiddenLayers
    
    if i == opt.NumOfHiddenLayers
        outputMode = 'last';
    else
        outputMode = 'sequence';
    end
    
    layers = [layers
        gruLayer(opt.NumOfUnits(i),'OutputMode',outputMode)
    ];
end

layers = [layers
    dropoutLayer(0.5)
    fullyConnectedLayer(1)
    regressionLayer
];

%% ================== TRAIN OPTIONS ==================
options = trainingOptions('adam', ...
    'MaxEpochs',50, ...
    'MiniBatchSize',16, ...
    'InitialLearnRate',0.005, ...     % stabilize edildi
    'GradientThreshold',1, ...        % önemli
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropFactor',0.2, ...
    'LearnRateDropPeriod',125, ...
    'Shuffle','never', ...             % ZAMAN SERİSİ İÇİN: sırayı koru (değişen tek satır)
    'Verbose',1, ...
    'Plots','none', ...                % Figure açılmasını engelle
    'ExecutionEnvironment','cpu');

%% ================== TRAIN ==================
fprintf('\nGRU eğitimi başlıyor...\n');
net = trainNetwork(XTrain, YTrain, layers, options);

%% ================== PREDICT ==================
YPredTrain = predict(net, XTrain);
YPredTest  = predict(net, XTest);

%% ================== DENORMALIZATION ==================
YPredTrain_denorm = YPredTrain * (data_max - data_min + eps) + data_min;
YTrain_denorm     = YTrain * (data_max - data_min + eps) + data_min;

YPredTest_denorm  = YPredTest * (data_max - data_min + eps) + data_min;
YTest_denorm      = YTest * (data_max - data_min + eps) + data_min;

%% ================== METRİKLER ==================
mseTrain=mean((YTrain_denorm - YPredTrain_denorm).^2);
rmseTrain = sqrt(mean((YTrain_denorm - YPredTrain_denorm).^2));
maeTrain  = mean(abs(YTrain_denorm - YPredTrain_denorm));
mapeTrain = mean(abs((YTrain_denorm - YPredTrain_denorm) ./ (YTrain_denorm + eps))) * 100;

R2Train = 1 - sum((YTrain_denorm - YPredTrain_denorm).^2) / ...
              sum((YTrain_denorm - mean(YTrain_denorm)).^2);

mseTest=mean((YTest_denorm - YPredTest_denorm).^2);
rmseTest = sqrt(mean((YTest_denorm - YPredTest_denorm).^2));
maeTest  = mean(abs(YTest_denorm - YPredTest_denorm));
mapeTest = mean(abs((YTest_denorm - YPredTest_denorm) ./ (YTest_denorm + eps))) * 100;

R2Test = 1 - sum((YTest_denorm - YPredTest_denorm).^2) / ...
             sum((YTest_denorm - mean(YTest_denorm)).^2);

%% ================== TABLO ==================
Metric = {'MSE';'RMSE'; 'MAE'; 'MAPE (%)'; 'R²'};

Train = [mseTrain; rmseTrain; maeTrain; mapeTrain; R2Train];
Test  = [mseTest; rmseTest; maeTest; mapeTest; R2Test];

ResultTable = table(Metric, Train, Test);

disp(' ');
disp('========== GRU FAIR COMPARISON ==========');
disp(ResultTable);

%% ================== EXCEL ==================
writetable(ResultTable,'GRU_Fair_Results.xlsx');

%% ================== PLOT ==================
figure;

subplot(1,2,1);
plot(YTest_denorm,'b','LineWidth',1.5);
hold on;
plot(YPredTest_denorm,'r--','LineWidth',1.5);
legend('Gerçek','GRU Tahmin');
title('GRU Test Sonuçları');
grid on;

subplot(1,2,2);
scatter(YTest_denorm, YPredTest_denorm, 40, 'filled');
hold on;
plot([min(YTest_denorm) max(YTest_denorm)], ...
     [min(YTest_denorm) max(YTest_denorm)], 'k--');
xlabel('Gerçek');
ylabel('Tahmin');
title(sprintf('R² = %.4f', R2Test));
grid on;
axis equal;

% ===== STANDARD OUTPUT =====
rmse_out = rmseTest;
y_true_out = YTest_denorm;
y_pred_out = YPredTest_denorm;

%% ===== TRAIN & TEST METRICS FOR VALIDATION =====
%% ----- TEST METRICS -----
test_mse_out = mseTest;
test_rmse_out = rmseTest;
test_mae_out = maeTest;
test_r2_out = R2Test;
test_true_out = YTest_denorm;
test_pred_out = YPredTest_denorm;

%% ----- TRAIN METRICS -----
train_mse_out = mseTrain;
train_rmse_out = rmseTrain;
train_mae_out = maeTrain;
train_r2_out = R2Train;
train_true_out = YTrain_denorm;
train_pred_out = YPredTrain_denorm;

%end