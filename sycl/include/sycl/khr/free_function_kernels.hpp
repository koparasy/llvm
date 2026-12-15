//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains the implementation of the sycl_khr_free_function_kernels
/// extension.
///
//===----------------------------------------------------------------------===//
#pragma once

#ifdef __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS

#include <sycl/detail/get_device_kernel_info.hpp>
#include <sycl/ext/oneapi/experimental/enqueue_functions.hpp>
#include <sycl/ext/oneapi/experimental/free_function_traits.hpp>
#include <sycl/kernel_bundle.hpp>
#include <sycl/khr/free_function_commands.hpp>
#include <sycl/nd_item.hpp>

#include <tuple>
#include <type_traits>

#ifdef __SYCL_DEVICE_ONLY__
#define SYCL_KHR_KERNEL()                                                      \
  [[__sycl_detail__::add_ir_attributes_function("sycl-khr-kernel", 1)]]
#else
#define SYCL_KHR_KERNEL()
#endif

// Lets a launch function's kernel argument name the kernel directly. With
// __SYCL_KHR_KERNEL_NAME_IMPLICIT(T), the named kernel may also take a leading
// parameter of type T, which the launch provides.
#if defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::sycl_kernel_name)
#define __SYCL_KHR_KERNEL_NAME [[clang::sycl_kernel_name]]
#define __SYCL_KHR_KERNEL_NAME_IMPLICIT(T) [[clang::sycl_kernel_name(T)]]
#endif
#endif
#ifndef __SYCL_KHR_KERNEL_NAME
#define __SYCL_KHR_KERNEL_NAME
#define __SYCL_KHR_KERNEL_NAME_IMPLICIT(T)
#endif

namespace sycl {
inline namespace _V1 {
namespace khr {

// Identifies a free function kernel. A launch function's parameter of this
// type may take the kernel's name (see __SYCL_KHR_KERNEL_NAME).
template <auto *Func> struct __SYCL_TYPE(kernel_function) kernel_function_s {};

template <auto *Func> inline constexpr kernel_function_s<Func> kernel_function;

} // namespace khr

namespace detail::khr_free_function_kernels {

template <auto *Func>
using params_t =
    ext::oneapi::experimental::detail::free_function_kernel_params_t<Func>;

template <typename T> struct is_nd_item : std::false_type {};
template <int Dimensions>
struct is_nd_item<nd_item<Dimensions>> : std::true_type {};

// Whether the first parameter of Func is an nd_item taken by value, of any
// dimensions. The device compiler initializes that parameter with the nd_item
// of the calling work-item; it is not a kernel argument.
template <auto *Func, typename Params = params_t<Func>>
struct takes_nd_item : std::false_type {};
template <auto *Func, typename First, typename... Rest>
struct takes_nd_item<Func, std::tuple<First, Rest...>>
    : is_nd_item<std::remove_cv_t<First>> {};

template <typename Params> struct drop_first;
template <typename First, typename... Rest>
struct drop_first<std::tuple<First, Rest...>> {
  using type = std::tuple<Rest...>;
};

// The parameters of Func that are kernel arguments: all of them, except a
// leading nd_item.
template <auto *Func, bool = takes_nd_item<Func>::value>
struct kernel_arg_params {
  using type = params_t<Func>;
};
template <auto *Func> struct kernel_arg_params<Func, true> {
  using type = typename drop_first<params_t<Func>>::type;
};
template <auto *Func>
using kernel_arg_params_t = typename kernel_arg_params<Func>::type;

// Whether Func can be launched by launch_grouped over Dimensions dimensions
// with Args: either its first parameter is an nd_item<Dimensions> and Args are
// the arguments for the remaining parameters, or it takes no leading nd_item
// and Args are the arguments for all of its parameters.
template <auto *Func, int Dimensions, typename... Args>
constexpr bool is_grouped_launchable() {
  if constexpr (takes_nd_item<Func>::value)
    return std::is_same_v<
               std::remove_cv_t<std::tuple_element_t<0, params_t<Func>>>,
               nd_item<Dimensions>> &&
           std::is_invocable_v<decltype(Func), nd_item<Dimensions>, Args...>;
  else
    return std::is_invocable_v<decltype(Func), Args...>;
}

template <auto *Func, typename... Args>
using enable_if_task_launchable_t =
    std::enable_if_t<is_khr_kernel_v<Func> && !takes_nd_item<Func>::value &&
                     std::is_invocable_v<decltype(Func), Args...>>;

template <auto *Func, int Dimensions, typename... Args>
using enable_if_grouped_launchable_t =
    std::enable_if_t<is_khr_kernel_v<Func> &&
                     is_grouped_launchable<Func, Dimensions, Args...>()>;

} // namespace detail::khr_free_function_kernels

namespace khr {

template <auto *Func, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_task_launchable_t<Func,
                                                                     Args...>
launch_task(const queue &q, __SYCL_KHR_KERNEL_NAME kernel_function_s<Func>,
            Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::single_task_free_submit<
      ffk::params_t<Func>, Args...>(q,
                                    &sycl::detail::getDeviceKernelInfo<Func>(),
                                    std::forward<Args>(args)...);
}

template <auto *Func, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_task_launchable_t<Func,
                                                                     Args...>
launch_task(handler &h, __SYCL_KHR_KERNEL_NAME kernel_function_s<Func>,
            Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::setKernelArgs<ffk::params_t<Func>>(
      h, std::forward<Args>(args)...);
  h.single_task_free_function(&sycl::detail::getDeviceKernelInfo<Func>());
}

// If the first parameter of the kernel is an nd_item<Dims>, Args are the
// arguments for its other parameters, and the kernel receives the nd_item of
// the calling work-item.
template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_grouped_launchable_t<
    Func, Dims, Args...>
launch_grouped(const queue &q, range<Dims> global, range<Dims> local,
               __SYCL_KHR_KERNEL_NAME_IMPLICIT(nd_item<Dims>)
                   kernel_function_s<Func>,
               Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::nd_launch_free_submit<
      Dims, ffk::kernel_arg_params_t<Func>, Args...>(
      q, nd_range<Dims>(global, local),
      &sycl::detail::getDeviceKernelInfo<Func>(), std::forward<Args>(args)...);
}

template <auto *Func, int Dims, typename... Args>
sycl::detail::khr_free_function_kernels::enable_if_grouped_launchable_t<
    Func, Dims, Args...>
launch_grouped(handler &h, range<Dims> global, range<Dims> local,
               __SYCL_KHR_KERNEL_NAME_IMPLICIT(nd_item<Dims>)
                   kernel_function_s<Func>,
               Args &&...args) {
  namespace ffk = sycl::detail::khr_free_function_kernels;
  ext::oneapi::experimental::detail::setKernelArgs<
      ffk::kernel_arg_params_t<Func>>(h, std::forward<Args>(args)...);
  h.nd_launch_free_function(&sycl::detail::getDeviceKernelInfo<Func>(),
                            nd_range<Dims>(global, local),
                            ext::oneapi::experimental::empty_properties_t{});
}

template <auto *Func>
std::enable_if_t<sycl::detail::is_khr_kernel_v<Func>, kernel_id>
get_kernel_id() {
  return sycl::detail::get_kernel_id_impl(sycl::detail::string_view(
      sycl::detail::FreeFunctionInfoData<Func>::getFunctionName()));
}

} // namespace khr
} // namespace _V1
} // namespace sycl

#endif // __DPCPP_ENABLE_UNFINISHED_KHR_EXTENSIONS
