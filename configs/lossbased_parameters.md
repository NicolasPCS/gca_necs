axis: x --> Defines the symmetry plane.

plane_mode: target_bbox --> It defines how the symmetry plane is being calculated. target_bbox means: use the same bbox of the target shape (y.C: plane = (min_x_target + max_x_target) / 2). If mode is "fixed", then the plane_value's value should be used for the plane value.

consistency_weight: 0.001: Penalization weight of symmetry. This is important, because we want to guide the network to *learn*, not to *force* symmetry in some way. 

warmup_steps: 40000 --> Means that during the first 40000 steps, the symmetry loss would be zero. After *ramp_steps: 80000*, the *consistency_symmetry* would increase its value until it reaches 0.001.

skip_label_disagrement: true --> only compare reflected pairs if both has the same label in the target shape. For example, if "c" is occupied in the target, and its reflected counterpart not, then ignore that pair. That way, we ensure some real asymmetries already present in the training data.

probability_consistency: true --> Means that the comparison must be done at the probabilistic-level (sigmoid(logit_c) = sigmoid(logit_reflected)). When false, the comparison is made over logits (logit_c = logit_reflected).

1. Calcula el plano de simetria y refleja las coordenadas candidatas.
2. Verifica si las coordenadas pertenecen al target. Solo compara pares de coordenadas que existen en el sample real.
3. skip_label_disagreement=true --> ignora pares si una de las dos coordenadas no existe en el target.
4. Tomo los logits originales de ambos indices.
5. convierto ambos logits a probabilidades con sigmoid
6. comparo esas probabilidades

Al final, el target se usa solo para saber que coordenas deben compararse.