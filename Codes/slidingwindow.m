clear; clc;

addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Codes/functions');
addpath('/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/SVM-KM');

%using AdaBoost+SVM+KNN(N=1) model
model_path = 'AdaBoost_SVM_K1_KNN_Model.mat';
if ~isfile(model_path)
    error('not found search %s plz', model_path);
end
disp('loading model');
load(model_path, 'boosting_model');

%slidingwindow
window_size = [27, 18];  
step_size = 5;  
scale_factors = [1, 1.25]; 

%NMS
nms_threshold = 0.1; 
confidence_threshold = 0.05; 

large_image_path = '/Users/lewismcgrogan/Documents/MATLAB/CSC3067_Group_Project/CSC3067 Group Project/Data/images/large_test_images/im5.jpg';
large_image = imread(large_image_path);

all_boxes = [];
all_scores = [];

disp('detection started');

for scale = scale_factors
    scaled_image = imresize(large_image, 1/scale);
    [img_height, img_width] = size(scaled_image);

    for y = 1:step_size:(img_height - window_size(1))
        for x = 1:step_size:(img_width - window_size(2))
            current_window = scaled_image(y:(y + window_size(1) - 1), x:(x + window_size(2) - 1));

            %this one is using HOG
            current_feature = hog_feature_vector(current_window);

            final_decision_value = 0;

            for t = 1:length(boosting_model.boosting_models)
                %using weak calssifiers
                xsup = boosting_model.boosting_models{t}.svm.xsup;
                w = boosting_model.boosting_models{t}.svm.w;
                w0 = boosting_model.boosting_models{t}.svm.w0;
                kernel = boosting_model.boosting_models{t}.svm.kernel;
                kerneloption = boosting_model.boosting_models{t}.svm.kerneloption;

                %SVM
                svm_test_feature = current_feature * xsup';

                %KNN
                knn_model = boosting_model.boosting_models{t}.knn;
                distances = sum((knn_model.features - svm_test_feature).^2, 2);
                [~, nearest_index] = min(distances);
                knn_predicted_label = knn_model.labels(nearest_index);

                %final calculate
                final_decision_value = final_decision_value + boosting_model.alpha_values(t) * knn_predicted_label;
            end

            if final_decision_value > confidence_threshold
                original_x = round(x * scale);
                original_y = round(y * scale);
                original_width = round(window_size(2) * scale);
                original_height = round(window_size(1) * scale);
                all_boxes = [all_boxes; original_x, original_y, original_width, original_height];
                all_scores = [all_scores; final_decision_value];
            end
        end
    end
end

%apply NMS
selected_indices = nms(all_boxes, all_scores, nms_threshold);
selected_boxes = all_boxes(selected_indices, :);

figure;
imshow(large_image);
title('After NMS');
hold on;
for i = 1:size(selected_boxes, 1)
    rectangle('Position', selected_boxes(i, :), 'EdgeColor', 'g', 'LineWidth', 2);
end
hold off;
