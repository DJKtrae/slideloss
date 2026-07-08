clc;clear;close all
    % --- 1. 数据准备 ---
    fileData = load("Australian.mat");
    X = fileData.X;
    Y = fileData.Y;
    
    % 预处理: Z-score 归一化 & 去除 NaN
    X = normalize(X, "zscore");
    X = X(:, ~any(isnan(X), 1));
    
    % 交叉验证划分
    rng(1); % 固定随机种子
    conf.numFolds     = 5;
    cv = cvpartition(Y, 'KFold', conf.numFolds);
   
    % 只取第1折 (Fold 1)
    trainIdx = training(cv, 1);
    testIdx  = test(cv, 1);
    X_train = X(trainIdx, :);
    y_train = Y(trainIdx);
    X_test  = X(testIdx, :);
    y_test  = Y(testIdx);
    
    % Min-Max 归一化 (使用训练集参数)
    min_val = min(X_train);
    max_val = max(X_train);
    range_val = max_val - min_val;
    range_val(range_val == 0) = 1; % 防止除以0
    
    X_train_norm = (X_train - min_val) ./ range_val;
    X_test_norm  = (X_test  - min_val) ./ range_val;
    
    % --- 2. 算法运行 (Algorithms) ---
    % A. SSVM (Our Method)
    ParaSSVM.C  =0.1;
    ParaSSVM.tau  =0.1;
    ParaSSVM.maxit = 300;
    ParaSSVM.gamma = 1;
    ParaSSVM.R = 5;
    out_SSVM = SSVM_git(X_train_norm, y_train, ParaSSVM);
     w =out_SSVM.w; b =out_SSVM.b ;
    [Accu_test,Y_pred]=PreParAccu(w,b,X_test,y_test);
