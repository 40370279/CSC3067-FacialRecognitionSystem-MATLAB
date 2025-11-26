% Train_Raw_KNN.m
clear; close all; clc;

% 加载训练数据
disp('加载训练数据...');
[train_images, train_labels] = loadFaceImages('./data/face_train.cdataset');

% 使用原始像素值作为特征
disp('提取原始像素特征...');
train_features = double(train_images); % 直接将像素值用作特征

% 训练 KNN 分类器
disp('训练 KNN 分类器...');
model.k = 5; % K 值
model.features = train_features;
model.labels = train_labels;

% 保存模型
save('./results/Raw_KNN_model.mat', 'model');
disp('原始像素 + KNN 模型训练完成，并已保存到 ./results/Raw_KNN_model.mat');