#!/bin/sbcl --script

(load (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname)))
(ql:quickload '("ltk" "cffi"))
(cffi:define-foreign-library libai-accelerate (:unix "./a.out") (t (:default "libai-accelerate")))
(cffi:use-foreign-library libai-accelerate)
(cffi:defcfun ("hs_init" hs-init) :void (argc :int) (argv :pointer))
(cffi:defcfun ("hs_exit" hs-exit) :void)
(cffi:defcfun ("loadANNSTDouble" loadANNSTDouble) :pointer (str :string))
(cffi:defcfun ("inferANNLayerCDouble" inferANNLayerCDouble) :pointer (ann :pointer ) (inp :pointer)) 

(let ((args (cffi:foreign-string-alloc "mnist-bin.lisp")))
	(hs-init 0 args)
)

(let ((ann (loadANNSTDouble (cffi:foreign-string-alloc "adam.safetensor")) ))
	(ltk:with-ltk () 
		(let* ((img (ltk:make-image))
			(lbl (ltk:widget-path img))
			(canvas (make-instance 'ltk:canvas :width 250 :height 250)))
			(ltk:format-wish "~a configure -width ~a -height ~a" lbl 200 200)
			(ltk:format-wish "~a put ~a -to 0 0 ~a ~a" lbl "black" 200 200)
			(ltk:create-image canvas 25 25 :image img)
			(ltk:pack canvas)

		)
	)
	
)

	
(hs-exit)
