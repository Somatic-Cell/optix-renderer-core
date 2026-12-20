#include <renderer/optix_scene/triangle_scene.hpp>

#include <renderer/optix_backend/error.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <optix_stubs.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace renderer::optix_scene
{
namespace cuda = cuda_driver_wrapper;
namespace
{
using cuda_render_math::vec3f;

static_assert(std::is_standard_layout_v<vec3f> && std::is_trivially_copyable_v<vec3f>);
static_assert(
    offsetof(vec3f, x) == 0 
    && offsetof(vec3f, y) == sizeof(float)
    && offsetof(vec3f, z) == 2 * sizeof(float)
);

using Face = std::array<std::uint32_t, 3>;

static_assert(sizeof(Face) == 3 * sizeof(std::uint32_t));
static_assert(alignof(vec3f) == alignof(std::uint32_t));

unsigned int device_limit(OptixDeviceContext context, OptixDeviceProperty property)
{
    unsigned int limit{};
    optix_backend::check_optix(optixDeviceContextGetProperty(context, property, &limit, sizeof(limit)),
        "optixDeviceContextGetProperty");
    return limit;
}

struct AccelBuild
{
    OptixBuildInput input{};
    OptixAccelBufferSizes sizes{};

    void measure(OptixDeviceContext context, const OptixAccelBuildOptions& options)
    {
        optix_backend::check_optix(optixAccelComputeMemoryUsage(context, &options, &input, 1, &sizes),
            "optixAccelComputeMemoryUsage");
    }

    OptixTraversableHandle submit(
        OptixDeviceContext              context, 
        CUstream                        stream,
        const OptixAccelBuildOptions&   options, 
        const cuda::DeviceBuffer&       scratch,
        const cuda::DeviceBuffer&       output
    ) const
    {
        OptixTraversableHandle handle{};
        optix_backend::check_optix(optixAccelBuild
            (
                context, 
                stream, 
                &options, 
                &input, 
                1,
                scratch.device_ptr(), 
                scratch.size_bytes(), 
                output.device_ptr(), 
                output.size_bytes(),
                &handle, 
                nullptr, 
                0
            ), 
            "optixAccelBuild"
        );

        return handle;
    }
};

struct GasBuild : AccelBuild
{
    // OptixBuildInput は，CPU 側に置いた頂点バッファのアドレスを参照する．
    CUdeviceptr vertex_address{};

    void prepare(const TriangleMeshView& mesh)
    {
        static constexpr unsigned int flags = OPTIX_GEOMETRY_FLAG_NONE;
        vertex_address              = reinterpret_cast<CUdeviceptr>(mesh.positions);
        input.type                  = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        
        auto& array                 = input.triangleArray;
        array.vertexFormat          = OPTIX_VERTEX_FORMAT_FLOAT3;
        array.vertexStrideInBytes   = sizeof(vec3f);
        array.numVertices           = mesh.vertex_count;
        array.vertexBuffers         = &vertex_address;
        array.indexFormat           = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        array.indexStrideInBytes    = sizeof(Face);
        array.numIndexTriplets      = mesh.triangle_count;
        array.indexBuffer           = reinterpret_cast<CUdeviceptr>(mesh.vertex_indices);
        array.flags                 = &flags;
        array.numSbtRecords         = 1;
    }
};

OptixInstance make_instance(
    const scene::MeshInstance& placement, 
    unsigned int instance_index,
    unsigned int sbt_offset,
    OptixTraversableHandle gas
)
{
    const auto& t = placement.object_to_world;
    OptixInstance result{};
    
    for (int row = 0; row < 3; ++row)
    {
        for (int col = 0; col < 3; ++col)
        {
            result.transform[4 * row + col] = t.linear(row, col);
        }
    }

    result.transform[3]     = t.translation.x;
    result.transform[7]     = t.translation.y;
    result.transform[11]    = t.translation.z;
    
    result.instanceId       = instance_index;
    result.sbtOffset        = sbt_offset;
    result.visibilityMask   = 255;
    result.traversableHandle = gas;
    
    return result;
}

// メッシュごとに頂点，三角形の頂点番号，ローカル幾何法線を順に格納する
TriangleMeshView pack_mesh(
    const scene::TriangleMesh& mesh, 
    CUdeviceptr address, 
    std::byte* bytes
)
{
    const auto positions    = std::span(mesh.positions);
    const auto triangles    = std::span(mesh.triangles);
    const auto index_offset = positions.size_bytes();
    const auto normal_offset = index_offset + triangles.size_bytes();
    const auto shading_offset = normal_offset + triangles.size() * sizeof(vec3f);
    
    std::memcpy(
        bytes, 
        positions.data(), 
        positions.size_bytes()
    );

    std::memcpy(
        bytes + index_offset, 
        triangles.data(), 
        triangles.size_bytes()
    );

    for (std::size_t i = 0; i < triangles.size(); ++i)
    {
        const vec3f normal = scene::geometric_normal(mesh, triangles[i]);
        std::memcpy(
            bytes + normal_offset + i * sizeof(normal), 
            &normal, 
            sizeof(normal)
        );
    }

    if (!mesh.normals.empty())
    {
        std::memcpy(
            bytes + shading_offset, 
            mesh.normals.data(), 
            mesh.normals.size() * sizeof(vec3f)
        );
    }

    return {
        reinterpret_cast<const vec3f*>(address),
        reinterpret_cast<const std::uint32_t*>(address + index_offset),
        reinterpret_cast<const vec3f*>(address + normal_offset),
        static_cast<std::uint32_t>(
            positions.size()), 
            static_cast<std::uint32_t>(triangles.size()
        ),
        mesh.normals.empty() ? nullptr : reinterpret_cast<const vec3f*>(address + shading_offset)
    };
}

std::size_t packed_size(const scene::TriangleMesh& mesh)
{
    return std::span(mesh.positions).size_bytes() 
        + mesh.triangles.size() * (sizeof(Face) + sizeof(vec3f))
        + std::span(mesh.normals).size_bytes();
}

struct BuildStorage
{
    cuda::PinnedHostBuffer geometry_upload;
    cuda::PinnedHostBuffer instance_upload;
    cuda::DeviceBuffer instances;
    cuda::DeviceBuffer scratch;
};
} // namespace

struct TriangleScene::Impl
{
    std::vector<TriangleMeshView>   meshes;
    cuda::DeviceBuffer              geometry;
    std::vector<cuda::DeviceBuffer> gases;
    cuda::DeviceBuffer              ias;
    OptixTraversableHandle          handle{};
    std::optional<BuildStorage>     build_storage{std::in_place};
    cuda::Event                     ready;

    explicit Impl(CUcontext context) : ready(context) {}

    void prepare_geometry(
        const scene::TriangleScene&         source, 
        const optix_backend::DeviceContext& context
    )
    {
        const auto primitive_limit = device_limit(
            context.handle(), 
            OPTIX_DEVICE_PROPERTY_LIMIT_MAX_PRIMITIVES_PER_GAS
        );

        std::size_t bytes = 0;
        
        for (const auto& mesh : source.meshes)
        {
            if (!mesh.normals.empty() && mesh.normals.size() != mesh.positions.size())
            {
                throw std::invalid_argument("Vertex normal count differs from positions");
            }
            if (mesh.triangles.empty() || mesh.positions.empty())
            {
                throw std::invalid_argument("A GAS requires a nonempty triangle mesh");
            }

            if (!std::in_range<unsigned int>(mesh.positions.size()) || mesh.triangles.size() > primitive_limit)
            {
                throw std::length_error("Mesh exceeds OptiX triangle build input limits");
            }

            bytes += packed_size(mesh);
        }

        geometry = cuda::DeviceBuffer(context.cuda_context(), bytes);
        auto& upload = build_storage->geometry_upload;
        upload = cuda::PinnedHostBuffer(context.cuda_context(), bytes);
        meshes.reserve(source.meshes.size());
        std::size_t offset = 0;
        for (const auto& mesh : source.meshes)
        {
            meshes.push_back(
                pack_mesh(
                    mesh, 
                    geometry.device_ptr() + offset, 
                    upload.bytes().data() + offset
                )
            );

            offset += packed_size(mesh);
        }
    }

    std::size_t prepare_gases(
        std::span<GasBuild> gas_builds, 
        const optix_backend::DeviceContext& context,
        const OptixAccelBuildOptions& options
    )
    {
        std::size_t scratch_bytes = 0;
        gases.reserve(meshes.size());
        for (std::size_t i = 0; i < meshes.size(); ++i)
        {
            auto& gas = gas_builds[i];
            gas.prepare(meshes[i]);
            gas.measure(context.handle(), options);
            gases.emplace_back(context.cuda_context(), gas.sizes.outputSizeInBytes);
            scratch_bytes = (std::max)(scratch_bytes, gas.sizes.tempSizeInBytes);
        }
        return scratch_bytes;
    }

    AccelBuild prepare_ias(
        std::size_t instance_count, 
        std::size_t gas_scratch_bytes,
        const optix_backend::DeviceContext& context, 
        const OptixAccelBuildOptions& options
    )
    {
        auto& staging = *build_storage;
        staging.instances = cuda::DeviceBuffer(context.cuda_context(), instance_count * sizeof(OptixInstance));
        staging.instance_upload = cuda::PinnedHostBuffer(context.cuda_context(), staging.instances.size_bytes());

        AccelBuild ias_build;
        ias_build.input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        ias_build.input.instanceArray.instances = staging.instances.device_ptr();
        ias_build.input.instanceArray.numInstances = static_cast<unsigned int>(instance_count);
        ias_build.measure(context.handle(), options);

        ias = cuda::DeviceBuffer(context.cuda_context(), ias_build.sizes.outputSizeInBytes);

        // 同一ストリームで順に構築するため，作業領域をすべての GAS と IAS で共有する．
        const auto scratch_bytes = (std::max)(gas_scratch_bytes, ias_build.sizes.tempSizeInBytes);
        staging.scratch = cuda::DeviceBuffer(context.cuda_context(), scratch_bytes);
        return ias_build;
    }

    void build(
        const scene::TriangleScene& source, 
        const optix_backend::DeviceContext& context,
        const cuda::Stream& stream, 
        const InstanceSbtOffset& sbt_offset
    )
    {
        if (stream.context() != context.cuda_context())
        {
            throw std::invalid_argument("Build stream and OptiX context must belong to the same CUDA context");
        }

        if (source.instances.empty() || source.meshes.empty() || !sbt_offset)
        {
            throw std::invalid_argument("A triangle scene requires meshes, instances, and hit records");
        }

        cuda::ScopedCurrentContext current(context.cuda_context());
        const auto optix = context.handle();
        
        const auto max_sbt_offset = device_limit(optix, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_SBT_OFFSET);
        if (
            source.instances.size() > device_limit(optix, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCES_PER_IAS)
            || source.instances.size() - 1 > device_limit(optix, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID)
        )
        {
            throw std::length_error("Scene exceeds OptiX mesh or instance limits");
        }

        for (const auto& placement : source.instances)
        {
            if (placement.mesh_index >= source.meshes.size())
            {
                throw std::out_of_range("Instance references an unknown mesh");
            }
        }

        prepare_geometry(source, context);
        
        OptixAccelBuildOptions options{};
        
        options.buildFlags  = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
        options.operation   = OPTIX_BUILD_OPERATION_BUILD;
        
        std::vector<GasBuild> gas_builds(meshes.size());
        
        const auto gas_scratch_bytes = prepare_gases(gas_builds, context, options);
        const auto ias_build = prepare_ias(source.instances.size(), gas_scratch_bytes, context, options);
        
        auto& staging = *build_storage;
        std::vector<OptixTraversableHandle> handles(meshes.size());
        
        try
        {
            cuda::copy_host_to_device_async(
                geometry.view(), 
                staging.geometry_upload.view(), 
                stream
            );
            
            for (std::size_t i = 0; i < gas_builds.size(); ++i)
            {
                handles[i] = gas_builds[i].submit(optix, stream.handle(), options, staging.scratch, gases[i]);
            }
            for (std::size_t i = 0; i < source.instances.size(); ++i)
            {
                const auto& placement   = source.instances[i];
                const auto offset = sbt_offset(placement);
                if (offset > max_sbt_offset)
                    throw std::length_error("Instance SBT offset exceeds the OptiX device limit");
                const auto instance = make_instance(placement, static_cast<unsigned int>(i),
                    static_cast<unsigned int>(offset), handles[placement.mesh_index]);

                std::memcpy(
                    staging.instance_upload.bytes().data() + i * sizeof(instance), 
                    &instance, 
                    sizeof(instance)
                );
            }

            cuda::copy_host_to_device_async(staging.instances.view(), staging.instance_upload.view(), stream);
            
            handle = ias_build.submit(optix, stream.handle(), options, staging.scratch, ias);
            
            cuda::record_event(ready, stream);
            
            current.restore();
        }
        catch (...)
        {
            // 構築途中では完了イベントをまだ記録していない場合がある．解放前に投入済みの処理を待つ．
            try 
            { 
                cuda::synchronize_stream(stream); 
            }
            catch (const std::exception& error) 
            { 
                std::fprintf(stderr, "[OptiX scene cleanup] %s\n", error.what()); 
            }
            
            throw;
        }
    }
};

TriangleScene::TriangleScene(
    const scene::TriangleScene& source, 
    const optix_backend::DeviceContext& context,
    const cuda::Stream& stream, unsigned int hit_records_per_mesh
)
    : impl_(std::make_unique<Impl>(context.cuda_context()))
{
    if (hit_records_per_mesh == 0)
        throw std::invalid_argument("A mesh requires at least one hit record");
    impl_->build(source, context, stream, [hit_records_per_mesh](const scene::MeshInstance& placement)
    {
        return static_cast<std::size_t>(placement.mesh_index) * hit_records_per_mesh;
    });
}

TriangleScene::TriangleScene(const scene::TriangleScene& source, const optix_backend::DeviceContext& context,
    const cuda::Stream& stream, const InstanceSbtOffset& sbt_offset)
    : impl_(std::make_unique<Impl>(context.cuda_context()))
{
    impl_->build(source, context, stream, sbt_offset);
}

TriangleScene::~TriangleScene() noexcept
{
    if (!impl_->build_storage) 
    {
        return;
    }

    try { 
        cuda::synchronize_event(impl_->ready); 
    }
    catch (const std::exception& error) 
    { 
        std::fprintf(stderr, "[OptiX scene cleanup] %s\n", error.what()); 
    }
}

OptixTraversableHandle TriangleScene::handle() const noexcept 
{ 
    return impl_->handle; 
}

std::span<const TriangleMeshView> TriangleScene::meshes() const noexcept 
{
    return impl_->meshes; 
}

const cuda::Event& TriangleScene::ready_event() const noexcept 
{ 
    return impl_->ready; 
}

void TriangleScene::release_build_inputs()
{
    if (!impl_->build_storage) 
    {
        return;
    }

    cuda::synchronize_event(impl_->ready);
    
    auto& staging = *impl_->build_storage;
    staging.scratch.close();
    staging.instances.close();
    staging.geometry_upload.close();
    staging.instance_upload.close();
    
    impl_->build_storage.reset();
}

} // namespace renderer::optix_scene
