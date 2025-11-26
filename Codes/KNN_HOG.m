% Train
clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

train_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/train';
disp('loading');
[train_images, train_labels] = loadFaceImagesFromFolder(train_folder, 0);

disp('augmented');
augmented_images = [train_images; fliplr(train_images)];
augmented_labels = [train_labels; train_labels];

% HOG
height = 27; width = 18;
num_train = size(augmented_images, 1);
hog_feature_size = length(hog_feature_vector(reshape(augmented_images(1, :), [height, width])));
train_features = zeros(num_train, hog_feature_size);

for i = 1:num_train
    current_image = reshape(augmented_images(i, :), [height, width]);
    train_features(i, :) = hog_feature_vector(current_image);
    if mod(i, 10) == 0
        fprintf(' %d/%d images done...\n', i, num_train);
    end
end

k_values = [1, 3, 5, 7, 9];

for k = k_values
    disp(['Training KNN, K = ', num2str(k), '）...']);
    
    % Saving
    model.k = k;
    model.features = train_features;
    model.labels = augmented_labels;
    
    model_path = ['./KNN_HOG_Augmented_k', num2str(k), '_Model.mat'];
    save(model_path, 'model');
    disp(['KNN model（K = ', num2str(k), '）Saved to：' model_path]);
end


% Test
clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');

test_folder = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/test';

[test_images, test_labels] = loadFaceImagesFromFolder(test_folder, 0);

%HOG
height = 27; width = 18;
num_test = size(test_images, 1);
hog_feature_size = length(hog_feature_vector(reshape(test_images(1, :), [height, width])));
test_features = zeros(num_test, hog_feature_size);

for i = 1:num_test
    current_image = reshape(test_images(i, :), [height, width]);
    test_features(i, :) = hog_feature_vector(current_image);
    if mod(i, 10) == 0
        fprintf(' %d/%d images done...\n', i, num_test);
    end
end

k_values = [1, 3, 5, 7, 9];

for k = k_values
    model_path = ['./KNN_HOG_Augmented_k', num2str(k), '_Model.mat'];
    
    if ~isfile(model_path)
        error('KNN model not found search plz: %s', model_path);
    end
    
    load(model_path, 'model');
    
    predicted_labels = zeros(num_test, 1);
    
    for i = 1:num_test
        distances = sum((model.features - test_features(i, :)).^2, 2);
        
        [~, sorted_indices] = sort(distances);
        nearest_indices = sorted_indices(1:k);
        
        %Vote
        nearest_labels = model.labels(nearest_indices);
        predicted_labels(i) = mode(nearest_labels);
    end
    
    accuracy = sum(predicted_labels == test_labels) / num_test * 100;
    disp(['KNN model(augmented)（K = ', num2str(k), '）accuracy: ', num2str(accuracy), '%']);
end
