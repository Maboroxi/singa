#include "neurstore/compress/strategy/strategy.h"

#include <random>


bool SelectionStrategy::selectAsRepresentative(
    const TensorType::VectorFloat64 &representative_tensor,
    const TensorType::VectorFloat64 &tensor
) {
    const double probability = getProbability(representative_tensor, tensor);
    thread_local std::mt19937 gen(std::random_device{}());
    std::uniform_real_distribution<double> dis(0.0, 1.0);
    return dis(gen) < probability;
}
