clear; clc;

% 数据路径
train_folder = 'C:\Users\a\Desktop\CSC3067 Group Project\Data\images\train';

% 加载训练数据
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 1);

% 加载 Gabor 滤波器
gaborPath = 'C:\Users\a\Desktop\CSC3067 Group Project\Codes\functions\gabor.mat';
load(gaborPath, 'G');

% 提取 Gabor 特征
train_features = zeros(size(train_images, 1), 19440);
for i = 1:size(train_images, 1)
    train_features(i, :) = gabor_feature_vector(reshape(train_images(i, :), [27, 18]));
end

% Gabor 特征归一化
train_features = train_features ./ max(abs(train_features), [], 2);

% SVM 参数调整
disp('训练 SVM 分类器...');
lambda = 1e-3;         % 正则化参数
kernel = 'gaussian';   % 使用高斯核
kerneloption = 1;      % 核宽度参数

% 训练 SVM 分类器
model = SVMtraining(train_features, train_labels);

% 保存模型
save('C:\Users\a\Desktop\CSC3067 Group Project\results\gabor_svm_model.mat', 'model');
disp('SVM 模型训练完成并保存！');