// SAH-based Bounding Volume Hierarchy builder.
// Builds on CPU, flattens to GPU-friendly array of GpuBvhNode.
// Uses binned SAH for O(N log N) construction.

use crate::gpu_types::{GpuBvhNode, GpuTriangle};

const NUM_BINS: usize = 12;
const MAX_LEAF_SIZE: usize = 4;

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    pub fn grow_point(&mut self, p: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }

    pub fn grow_aabb(&mut self, other: &Aabb) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(other.min[i]);
            self.max[i] = self.max[i].max(other.max[i]);
        }
    }

    pub fn surface_area(&self) -> f32 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    pub fn centroid(&self) -> [f32; 3] {
        [
            (self.min[0] + self.max[0]) * 0.5,
            (self.min[1] + self.max[1]) * 0.5,
            (self.min[2] + self.max[2]) * 0.5,
        ]
    }

    pub fn longest_axis(&self) -> usize {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        if dx > dy && dx > dz {
            0
        } else if dy > dz {
            1
        } else {
            2
        }
    }
}

/// Compute AABB of a triangle's vertices.
fn tri_aabb(tri: &GpuTriangle) -> Aabb {
    let mut aabb = Aabb::empty();
    aabb.grow_point(tri.v0);
    aabb.grow_point(tri.v1);
    aabb.grow_point(tri.v2);
    aabb
}

fn tri_centroid(tri: &GpuTriangle) -> [f32; 3] {
    [
        (tri.v0[0] + tri.v1[0] + tri.v2[0]) / 3.0,
        (tri.v0[1] + tri.v1[1] + tri.v2[1]) / 3.0,
        (tri.v0[2] + tri.v1[2] + tri.v2[2]) / 3.0,
    ]
}

struct BvhBuildNode {
    aabb: Aabb,
    left_or_first: u32,
    tri_count: u32,
}

/// Build a BVH from triangles. Returns (gpu_nodes, reordered_triangles).
pub fn build_bvh(triangles: &[GpuTriangle]) -> (Vec<GpuBvhNode>, Vec<GpuTriangle>) {
    let n = triangles.len();
    if n == 0 {
        return (
            vec![GpuBvhNode {
                aabb_min: [0.0; 3],
                left_or_first: 0,
                aabb_max: [0.0; 3],
                tri_count: 0,
            }],
            vec![],
        );
    }

    // Working copy of triangle indices (we reorder these)
    let mut tri_indices: Vec<usize> = (0..n).collect();
    let centroids: Vec<[f32; 3]> = triangles.iter().map(|t| tri_centroid(t)).collect();
    let tri_aabbs: Vec<Aabb> = triangles.iter().map(|t| tri_aabb(t)).collect();

    // Pre-allocate nodes (max 2*N - 1 for a binary tree)
    let mut nodes: Vec<BvhBuildNode> = Vec::with_capacity(2 * n);

    // Create root node
    let mut root_aabb = Aabb::empty();
    for &idx in &tri_indices {
        root_aabb.grow_aabb(&tri_aabbs[idx]);
    }
    nodes.push(BvhBuildNode {
        aabb: root_aabb,
        left_or_first: 0,
        tri_count: n as u32,
    });

    // Recursively subdivide
    subdivide(
        0,
        &mut nodes,
        &mut tri_indices,
        &centroids,
        &tri_aabbs,
    );

    // Build reordered triangle array
    let reordered: Vec<GpuTriangle> = tri_indices.iter().map(|&i| triangles[i]).collect();

    // Convert to GPU nodes
    let gpu_nodes: Vec<GpuBvhNode> = nodes
        .iter()
        .map(|n| GpuBvhNode {
            aabb_min: n.aabb.min,
            left_or_first: n.left_or_first,
            aabb_max: n.aabb.max,
            tri_count: n.tri_count,
        })
        .collect();

    log::info!(
        "BVH built: {} nodes, {} triangles",
        gpu_nodes.len(),
        reordered.len()
    );

    (gpu_nodes, reordered)
}

fn subdivide(
    node_idx: usize,
    nodes: &mut Vec<BvhBuildNode>,
    tri_indices: &mut [usize],
    centroids: &[[f32; 3]],
    tri_aabbs: &[Aabb],
) {
    let first = nodes[node_idx].left_or_first as usize;
    let count = nodes[node_idx].tri_count as usize;

    if count <= MAX_LEAF_SIZE {
        return; // Already a leaf
    }

    // Find best split using binned SAH
    let parent_aabb = nodes[node_idx].aabb;
    let parent_sa = parent_aabb.surface_area();
    if parent_sa <= 0.0 {
        return;
    }

    // Build centroid bounds
    let mut centroid_bounds = Aabb::empty();
    for i in first..first + count {
        centroid_bounds.grow_point(centroids[tri_indices[i]]);
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split = 0usize;

    // Try each axis
    for axis in 0..3 {
        let extent = centroid_bounds.max[axis] - centroid_bounds.min[axis];
        if extent <= 1e-7 {
            continue;
        }

        // Initialize bins
        let mut bin_aabb = [Aabb::empty(); NUM_BINS];
        let mut bin_count = [0u32; NUM_BINS];

        let inv_extent = NUM_BINS as f32 / extent;

        for i in first..first + count {
            let idx = tri_indices[i];
            let bin = ((centroids[idx][axis] - centroid_bounds.min[axis]) * inv_extent)
                .min(NUM_BINS as f32 - 1.0) as usize;
            bin_count[bin] += 1;
            bin_aabb[bin].grow_aabb(&tri_aabbs[idx]);
        }

        // Sweep from left to compute prefix costs
        let mut left_aabb = Aabb::empty();
        let mut left_count = 0u32;
        let mut prefix_sa = [0.0f32; NUM_BINS - 1];
        let mut prefix_count = [0u32; NUM_BINS - 1];

        for i in 0..NUM_BINS - 1 {
            left_aabb.grow_aabb(&bin_aabb[i]);
            left_count += bin_count[i];
            prefix_sa[i] = left_aabb.surface_area();
            prefix_count[i] = left_count;
        }

        // Sweep from right
        let mut right_aabb = Aabb::empty();
        let mut right_count = 0u32;

        for i in (1..NUM_BINS).rev() {
            right_aabb.grow_aabb(&bin_aabb[i]);
            right_count += bin_count[i];
            let split = i - 1;
            let cost = prefix_count[split] as f32 * prefix_sa[split]
                + right_count as f32 * right_aabb.surface_area();
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = split;
            }
        }
    }

    // Compare with leaf cost
    let leaf_cost = count as f32 * parent_sa;
    best_cost += 0.125 * parent_sa; // traversal cost
    if best_cost >= leaf_cost {
        return; // Keep as leaf
    }

    // Partition triangles
    let axis = best_axis;
    let extent = centroid_bounds.max[axis] - centroid_bounds.min[axis];
    let inv_extent = NUM_BINS as f32 / extent;
    let split_bin = best_split;

    let slice = &mut tri_indices[first..first + count];
    let mut i = 0;
    let mut j = slice.len();
    while i < j {
        let idx = slice[i];
        let bin = ((centroids[idx][axis] - centroid_bounds.min[axis]) * inv_extent)
            .min(NUM_BINS as f32 - 1.0) as usize;
        if bin <= split_bin {
            i += 1;
        } else {
            j -= 1;
            slice.swap(i, j);
        }
    }

    let left_count = i;
    if left_count == 0 || left_count == count {
        return; // Failed to split, keep as leaf
    }

    // Compute AABBs for children
    let mut left_aabb = Aabb::empty();
    for k in first..first + left_count {
        left_aabb.grow_aabb(&tri_aabbs[tri_indices[k]]);
    }
    let mut right_aabb = Aabb::empty();
    for k in first + left_count..first + count {
        right_aabb.grow_aabb(&tri_aabbs[tri_indices[k]]);
    }

    // Allocate children (always in pairs for GPU traversal)
    let left_child = nodes.len();
    nodes.push(BvhBuildNode {
        aabb: left_aabb,
        left_or_first: first as u32,
        tri_count: left_count as u32,
    });
    nodes.push(BvhBuildNode {
        aabb: right_aabb,
        left_or_first: (first + left_count) as u32,
        tri_count: (count - left_count) as u32,
    });

    // Convert current node to internal
    nodes[node_idx].left_or_first = left_child as u32;
    nodes[node_idx].tri_count = 0;

    // Recurse
    subdivide(left_child, nodes, tri_indices, centroids, tri_aabbs);
    subdivide(left_child + 1, nodes, tri_indices, centroids, tri_aabbs);
}
