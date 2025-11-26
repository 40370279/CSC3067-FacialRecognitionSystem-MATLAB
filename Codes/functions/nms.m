function selected_indices = nms(boxes, scores, threshold)
    if isempty(boxes)
        selected_indices = [];
        return;
    end

    [~, order] = sort(scores, 'descend');
    boxes = boxes(order, :);

    selected_indices = [];
    while ~isempty(boxes)
        selected_indices = [selected_indices; order(1)];
        if size(boxes, 1) == 1
            break;
        end

        %IOU
        xx1 = max(boxes(2:end, 1), boxes(1, 1));
        yy1 = max(boxes(2:end, 2), boxes(1, 2));
        xx2 = min(boxes(2:end, 1) + boxes(2:end, 3), boxes(1, 1) + boxes(1, 3));
        yy2 = min(boxes(2:end, 2) + boxes(2:end, 4), boxes(1, 2) + boxes(1, 4));

        w = max(0, xx2 - xx1 + 1);
        h = max(0, yy2 - yy1 + 1);
        intersection = w .* h;
        union_area = (boxes(1, 3) * boxes(1, 4)) + (boxes(2:end, 3) .* boxes(2:end, 4)) - intersection;

        iou = intersection ./ union_area;

        keep = find(iou <= threshold);
        boxes = boxes(keep + 1, :);
        order = order(keep + 1);
    end
end
