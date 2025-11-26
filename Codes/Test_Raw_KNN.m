% Test_Raw_KNN.m
clear; close all; clc;

% 加载测试数据和模型
disp('加载测试数据和模型...');
[test_images, test_labels] = loadFaceImages('./data/face_test.cdataset');
load('./results/Raw_KNN_model.mat');

% 使用原始像素值作为特征
disp('提取原始像素特征...');
test_features = double(test_images);

% 测试模型
disp('测试模型...');
predicted_labels = zeros(size(test_features, 1), 1);
for i = 1:size(test_features, 1)
    % 计算欧氏距离
    distances = vecnorm(test_features(i, :) - model.features, 2, 2);
    [~, idx] = sort(distances);
    nearest_labels = model.labels(idx(1:model.k));
    predicted_labels(i) = mode(nearest_labels); % 投票
end

% 计算准确率
accuracy = sum(predicted_labels == test_labels) / length(test_labels);
disp(['原始像素 + KNN 测试集准确率: ', num2str(accuracy)]);