clear; clc;

% 数据路径
test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';

% 加载测试数据
[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

% 加载 Gabor 滤波器
gaborPath = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions/gabor.mat';
load(gaborPath, 'G');

% 提取 Gabor 特征
test_features = zeros(size(test_images, 1), 19440);
for i = 1:size(test_images, 1)
    test_features(i, :) = gabor_feature_vector(reshape(test_images(i, :), [27, 18]));
end

% Gabor 特征归一化
test_features = test_features ./ max(abs(test_features), [], 2);

% 加载 SVM 模型
modelPath = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/results/gabor_svm_model.mat';
load(modelPath, 'model');

% 测试分类器
disp('测试 SVM 模型...');
predictions = zeros(size(test_labels));
for i = 1:size(test_features, 1)
    predictions(i) = SVMTesting(test_features(i, :), model);
end

% 计算准确率
accuracy = sum(predictions == test_labels) / length(test_labels);
disp(['测试准确率: ', num2str(accuracy * 100), '%']);