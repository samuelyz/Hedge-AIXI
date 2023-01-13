from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
import os

os.environ["CC"] = "g++"


extensions = [
    Extension(name = "MC_AIXI_CTW_Cy",
             language='c++',
             extra_compile_args=['-std=c++17'],
             extra_link_args=['-lboost_serialization', '-pthread', '-lboost_thread', '-lboost_timer', '-lboost_random'],
             sources=["cy_aixi/MC_AIXI_CTW_Cy.pyx", "cy_aixi/agent.cpp", "cy_aixi/PhiCTW.cpp", "cy_aixi/search.cpp"],
            undef_macros=["NDEBUG"]
    )
]

setup(
    ext_modules=cythonize(
        extensions, language_level=3, annotate=False
    )
)




# extensions = [
#     Extension("PhiBinCTW_Cy", sources=["PhiBinCTW_Cy.pyx"], languages='c++'
#             #   ,extra_compile_args=["-stdlib=libc++"], extra_link_args=["-stdlib=libc++"] # Needed for MacOS
#     )
# ]

# # , "PhiBinCTW.cpp", "PhiCTW.cpp"

# setup(
#     ext_modules=cythonize(
#         extensions, language_level=3, annotate=True)
# )




######
# Old compilation.


# extensions = [
#     Extension("pypredict", sources=["pypredict.pyx"], language='c++')#,libraries=['boost'])
# ]

# setup(
#     ext_modules= cythonize(
#         extensions, language_level=3, annotate=True)
# )



# setup(ext_modules=cythonize([Extension("pca", ["pca.pyx"], language='c++'),libraries='mlpack',]))


